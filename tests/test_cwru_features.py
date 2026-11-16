"""
Unit and integration tests for CWRU feature engineering module (Stage 3B.2).
Tests feature formulas, envelope filtering, characteristic frequency calculations,
boundary enforcement, sample weighting, and dataset reproducibility using synthetic fixtures.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from src.features.cwru_features import (
    ALL_FEATURE_NAMES,
    BPFI_MULTIPLIER,
    BPFO_MULTIPLIER,
    BSF_MULTIPLIER,
    ENV_EXTRA_EDGE_DISCARD_SAMPLES,
    FEATURE_FREQ_MAX_HZ,
    FS_TARGET,
    TIME_DOMAIN_FEATURE_NAMES,
    TWO_BSF_MULTIPLIER,
    WINDOW_LENGTH_SAMPLES,
    compute_characteristic_frequencies,
    compute_suggested_sample_weights,
    derive_specimen_group,
    design_envelope_bandpass_filter,
    extract_continuous_envelope,
    extract_freq_envelope_features,
    extract_recording_features,
    extract_time_domain_features,
)


def test_time_domain_formulas_synthetic():
    """Verify time-domain statistical metrics against known synthetic analytical signals."""
    # 1. Pure sine wave: amplitude A=2.0 on an integer FFT bin frequency
    # k = 32 cycles over 4096 samples -> f = 32 * (12000 / 4096) = 93.75 Hz
    # RMS = 2 / sqrt(2) = sqrt(2) ~ 1.41421356, P2P = 4.0
    t = np.arange(WINDOW_LENGTH_SAMPLES) / FS_TARGET
    f_sine = 32.0 * (FS_TARGET / WINDOW_LENGTH_SAMPLES)
    x_sine = 2.0 * np.sin(2.0 * np.pi * f_sine * t)

    feats = extract_time_domain_features(x_sine)
    assert np.isclose(feats["de_rms"], np.sqrt(2.0), rtol=1e-5)
    assert np.isclose(feats["de_peak_to_peak"], 4.0, rtol=1e-5)
    # Sine wave kurtosis is 1.5 in Pearson (Gaussian is 3.0)
    assert np.isclose(feats["de_kurtosis"], 1.5, atol=0.01)
    # Sine wave skewness is 0.0
    assert np.isclose(feats["de_skewness"], 0.0, atol=1e-5)
    # Crest factor for sine is sqrt(2) ~ 1.4142
    assert np.isclose(feats["de_crest_factor"], np.sqrt(2.0), rtol=1e-5)

    # 2. Gaussian white noise: kurtosis ~ 3.0, skewness ~ 0.0
    rng = np.random.default_rng(42)
    x_gauss = rng.standard_normal(20000)
    feats_gauss = extract_time_domain_features(x_gauss)
    assert np.isclose(feats_gauss["de_kurtosis"], 3.0, atol=0.15)
    assert np.isclose(feats_gauss["de_skewness"], 0.0, atol=0.1)


def test_zero_and_near_constant_inputs():
    """Verify zero and near-constant signals do not raise ZeroDivisionError and produce finite outputs."""
    # All zeros
    x_zeros = np.zeros(WINDOW_LENGTH_SAMPLES)
    feats_zero = extract_time_domain_features(x_zeros)
    for k, v in feats_zero.items():
        assert np.isfinite(v), f"Feature {k} was not finite for zero input"
    assert feats_zero["de_rms"] == 0.0
    assert feats_zero["de_kurtosis"] == 3.0  # Defined fallback

    # Constant signal
    x_const = np.ones(WINDOW_LENGTH_SAMPLES) * 5.0
    feats_const = extract_time_domain_features(x_const)
    for k, v in feats_const.items():
        assert np.isfinite(v), f"Feature {k} was not finite for constant input"
    assert np.isclose(feats_const["de_rms"], 5.0)
    assert feats_const["de_peak_to_peak"] == 0.0


def test_spectral_centroid_and_spread():
    """Verify spectral centroid correctly locates frequency peak and spread measures bandwidth."""
    t = np.arange(WINDOW_LENGTH_SAMPLES) / FS_TARGET
    f_target = 1500.0  # Hz
    x = np.sin(2.0 * np.pi * f_target * t)
    env = np.zeros_like(x)

    feats = extract_freq_envelope_features(
        w_x=x,
        w_env=env,
        shaft_freq_hz=30.0,
        bpfo_hz=105.0,
        bpfi_hz=160.0,
        two_bsf_hz=140.0,
        fs=FS_TARGET,
    )
    # Centroid should be within 1 FFT bin of target frequency (df ~ 2.93 Hz)
    assert np.abs(feats["spectral_centroid"] - f_target) < 3.0
    assert feats["spectral_spread"] < 10.0  # Pure tone has very narrow spread


def test_spectral_upper_limit_5khz_invariance():
    """Verify spectral features strictly ignore energy placed above 5,000 Hz."""
    t = np.arange(WINDOW_LENGTH_SAMPLES) / FS_TARGET
    df = FS_TARGET / WINDOW_LENGTH_SAMPLES  # ~2.9297 Hz
    # Exact FFT bin frequencies: 341 * df ~ 999.02 Hz (passband) and 1910 * df ~ 5595.70 Hz (stopband)
    f_pass = 341.0 * df
    f_stop = 1910.0 * df

    x_pass = np.sin(2.0 * np.pi * f_pass * t)
    x_stop = np.sin(2.0 * np.pi * f_stop * t) * 10.0  # Strong out-of-band tone
    x_combined = x_pass + x_stop
    env = np.zeros_like(t)

    feats_pass = extract_freq_envelope_features(
        w_x=x_pass,
        w_env=env,
        shaft_freq_hz=30.0,
        bpfo_hz=105.0,
        bpfi_hz=160.0,
        two_bsf_hz=140.0,
    )
    feats_comb = extract_freq_envelope_features(
        w_x=x_combined,
        w_env=env,
        shaft_freq_hz=30.0,
        bpfo_hz=105.0,
        bpfi_hz=160.0,
        two_bsf_hz=140.0,
    )

    # Centroid and spread must be identical because 5595.7 Hz is above the 5000 Hz cutoff
    assert np.isclose(feats_pass["spectral_centroid"], feats_comb["spectral_centroid"], atol=1e-3)
    assert np.isclose(feats_pass["spectral_spread"], feats_comb["spectral_spread"], atol=1e-3)
    assert np.isclose(feats_pass["high_freq_resonance_ratio"], feats_comb["high_freq_resonance_ratio"], atol=1e-3)


def test_resonance_band_magnitude_kurtosis():
    """Verify resonance magnitude kurtosis calculates moment over 2000-5000 Hz."""
    t = np.arange(WINDOW_LENGTH_SAMPLES) / FS_TARGET
    # Signal with a single sharp spectral peak at 3000 Hz inside the resonance band
    x = np.sin(2.0 * np.pi * 3000.0 * t)
    env = np.zeros_like(t)

    feats = extract_freq_envelope_features(
        w_x=x,
        w_env=env,
        shaft_freq_hz=30.0,
        bpfo_hz=105.0,
        bpfi_hz=160.0,
        two_bsf_hz=140.0,
    )
    # A single isolated line in an otherwise flat band has very high kurtosis
    assert feats["resonance_band_magnitude_kurtosis"] > 50.0


def test_envelope_filtering_and_hilbert_demodulation():
    """Verify Kaiser FIR bandpass filter and Hilbert transform recover amplitude modulation."""
    t = np.arange(12000) / FS_TARGET  # 1 second of signal
    f_carrier = 3000.0  # Hz (inside 2000-4800 Hz resonance band)
    f_mod = 120.0  # Hz (modulation frequency)

    # Amplitude-modulated signal: s(t) = [1 + 0.5 * cos(2*pi*f_mod*t)] * cos(2*pi*f_carrier*t)
    modulator = 1.0 + 0.5 * np.cos(2.0 * np.pi * f_mod * t)
    s = modulator * np.cos(2.0 * np.pi * f_carrier * t)

    env = extract_continuous_envelope(s, fs=FS_TARGET)
    assert len(env) == len(s)
    # Interior envelope should have mean ~0 (DC removed) and correlate strongly with pure 120 Hz modulation
    interior = env[500:11500]
    expected_mod = 0.5 * np.cos(2.0 * np.pi * f_mod * t[500:11500])
    corr = np.corrcoef(interior, expected_mod)[0, 1]
    assert corr > 0.95, f"Envelope demodulation correlation was {corr}, expected > 0.95"


def test_characteristic_frequencies_calculation():
    """Verify SKF 6205 bearing frequency multipliers and shaft speed conversions."""
    # Test nominal RPM 1772
    res_nom = compute_characteristic_frequencies(nominal_rpm=1772, measured_rpm=None)
    assert res_nom["rpm_source"] == "NOMINAL_CATALOGUE"
    assert np.isclose(res_nom["shaft_frequency_hz"], 1772.0 / 60.0)
    assert np.isclose(res_nom["bpfo_hz"], BPFO_MULTIPLIER * (1772.0 / 60.0))
    assert np.isclose(res_nom["bpfi_hz"], BPFI_MULTIPLIER * (1772.0 / 60.0))
    assert np.isclose(res_nom["two_bsf_hz"], TWO_BSF_MULTIPLIER * (1772.0 / 60.0))

    # Test measured RPM preference
    res_meas = compute_characteristic_frequencies(nominal_rpm=1772, measured_rpm=1774.5)
    assert res_meas["rpm_source"] == "MATLAB_VARIABLE"
    assert res_meas["effective_rpm"] == 1774.5
    assert np.isclose(res_meas["shaft_frequency_hz"], 1774.5 / 60.0)


def test_specimen_group_derivation():
    """Verify derived specimen grouping produces expected experimental labels."""
    assert derive_specimen_group("Normal", "None", "N/A") == "NORMAL_BASELINE"
    assert derive_specimen_group("Inner Race", "0.007", "N/A") == "IR_0.007"
    assert derive_specimen_group("Ball", "0.014", "N/A") == "BALL_0.014"
    assert derive_specimen_group("Outer Race", "0.021", "Centered") == "OR_0.021_Centered"
    assert derive_specimen_group("Outer Race", "0.021", "Orthogonal") == "OR_0.021_Orthogonal"


def test_suggested_sample_weights_balancing():
    """Verify sample weights balance class totals and handle variable recording window counts."""
    # Synthetic scenario:
    # Class A: 1 recording with 10 windows
    # Class B: 2 recordings with 20 windows each (40 windows total)
    rows = []
    for i in range(10):
        rows.append({"class_label": "ClassA", "recording_id": "rec_A1"})
    for i in range(20):
        rows.append({"class_label": "ClassB", "recording_id": "rec_B1"})
    for i in range(20):
        rows.append({"class_label": "ClassB", "recording_id": "rec_B2"})

    weights = compute_suggested_sample_weights(rows)
    assert len(weights) == 50
    assert np.isclose(sum(weights), 50.0)

    # Class A total weight should equal Class B total weight (25.0 each)
    w_a = sum(weights[:10])
    w_b = sum(weights[10:])
    assert np.isclose(w_a, 25.0)
    assert np.isclose(w_b, 25.0)

    # Recording B1 total weight should equal Recording B2 total weight
    w_b1 = sum(weights[10:30])
    w_b2 = sum(weights[30:50])
    assert np.isclose(w_b1, 12.5)
    assert np.isclose(w_b2, 12.5)


def test_feature_extraction_reproducibility():
    """Verify feature extraction is deterministic and produces identical float values on re-run."""
    rng = np.random.default_rng(123)
    raw_sig = rng.standard_normal(10000)
    meta = {
        "recording_id": "999",
        "original_filename": "test.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "measured_rpm": 1796.0,
    }

    rows1, _ = extract_recording_features(raw_sig, meta, extra_edge_discard=50)
    rows2, _ = extract_recording_features(raw_sig, meta, extra_edge_discard=50)

    assert len(rows1) == len(rows2)
    for r1, r2 in zip(rows1, rows2):
        for col in ALL_FEATURE_NAMES:
            assert np.isclose(r1[col], r2[col], atol=1e-12)


def test_feature_dataset_and_manifest_consistency():
    """Verify the generated CSV and manifest on disk match in row counts, columns, and properties."""
    csv_path = Path("data/processed/cwru_bearing/features/v1/cwru_features_v1.csv")
    manifest_path = Path("data/processed/cwru_bearing/features/v1/cwru_features_manifest.json")

    if not csv_path.exists() or not manifest_path.exists():
        pytest.skip("Dataset or manifest not yet generated on disk.")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    import pandas as pd
    df = pd.read_csv(csv_path)

    # 1,609 windows expected
    assert len(df) == 1609
    assert manifest["dataset_statistics"]["total_windows_extracted"] == 1609
    assert manifest["dataset_statistics"]["total_recordings_processed"] == 56

    # 16 features
    assert len(ALL_FEATURE_NAMES) == 16
    for col in ALL_FEATURE_NAMES:
        assert col in df.columns
        assert np.all(np.isfinite(df[col]))

    # Class distribution
    class_counts = df["class_label"].value_counts().to_dict()
    assert class_counts["Outer Race"] == 812
    assert class_counts["Inner Race"] == 348
    assert class_counts["Ball"] == 348
    assert class_counts["Normal"] == 101
