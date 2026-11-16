"""
Unit tests for CWRU signal processing and cohort harmonization module.
Validates filter frequency response specifications, sampling-rate conversion,
constant-signal preservation, passband sinusoid fidelity, stopband attenuation,
aliasing suppression, cohort harmonization metrics, edge transient discard,
and window capacity arithmetic.
"""

import numpy as np
import pytest

from src.features.cwru_preprocessing import (
    DECIMATION_FACTOR,
    FS_FAULT_RAW,
    FS_NORMAL_RAW,
    FS_TARGET,
    KAISER_12K_TAPS,
    KAISER_48K_TAPS,
    calculate_recording_window_capacity,
    compute_filter_frequency_response,
    compute_harmonization_metrics,
    decimate_normal_signal,
    design_kaiser_fir_filter,
    design_matching_12k_filter,
    design_remez_fir_filter,
    filter_fault_signal,
)


def test_kaiser_filter_design_and_dc_gain():
    """Verify Kaiser-301 filter has correct length, odd symmetry, and exact unit DC gain."""
    b = design_kaiser_fir_filter()
    assert len(b) == KAISER_48K_TAPS
    assert len(b) % 2 == 1, "Filter order must be odd for symmetric linear phase"

    # Symmetric impulse response
    assert np.allclose(b, b[::-1], atol=1e-12)

    # Unit DC gain (sum of coefficients == 1.0)
    assert np.isclose(np.sum(b), 1.0, atol=1e-12)


def test_matching_12k_filter_design():
    """Verify 75-tap Kaiser matching filter at 12 kHz has symmetric linear phase and unit DC gain."""
    b_12 = design_matching_12k_filter()
    assert len(b_12) == KAISER_12K_TAPS
    assert len(b_12) % 2 == 1
    assert np.allclose(b_12, b_12[::-1], atol=1e-12)
    assert np.isclose(np.sum(b_12), 1.0, atol=1e-12)


def test_cohort_harmonization_frequency_response():
    """Verify Normal 48 kHz decimation filter and Fault 12 kHz filter have matched responses."""
    b_48 = design_kaiser_fir_filter()
    b_12 = design_matching_12k_filter()

    harm = compute_harmonization_metrics(b_48, b_12)

    # In the entire passband (0 to 5000 Hz), effective response difference must be < 0.001 dB
    assert harm["passband_max_residual_diff_db"] < 0.001
    assert harm["is_harmonized_passband"] is True

    # At cutoff frequency (5500 Hz), difference must be < 0.1 dB
    assert abs(harm["diff_at_5500_hz_cutoff_db"]) < 0.1

    # Both must achieve high attenuation at 6000 Hz
    assert harm["normal_attenuation_at_6000_hz_db"] > 100.0
    assert harm["fault_attenuation_at_6000_hz_db"] > 100.0


def test_filter_metadata_and_padding_method():
    """Verify filter execution records explicit filtfilt zero-phase and padding settings."""
    b_48 = design_kaiser_fir_filter()
    b_12 = design_matching_12k_filter()
    raw_48 = np.ones(48000)
    raw_12 = np.ones(12000)

    _, meta_norm = decimate_normal_signal(raw_48, b=b_48, q=4, edge_discard_out_samples=150)
    assert meta_norm["filter_method"] == "filtfilt_zero_phase"
    assert meta_norm["pad_method"] == "pad_odd_reflection"
    assert meta_norm["fs_out_hz"] == FS_TARGET

    _, meta_fault = filter_fault_signal(raw_12, b=b_12, edge_discard_out_samples=150)
    assert meta_fault["filter_method"] == "filtfilt_zero_phase"
    assert meta_fault["pad_method"] == "pad_odd_reflection"
    assert meta_fault["fs_out_hz"] == FS_TARGET


def test_constant_dc_preservation():
    """Verify a constant signal x[n] = C passes through decimation without gain error."""
    b = design_kaiser_fir_filter()
    c_val = 2.718
    raw_dc = np.full(48000, c_val, dtype=np.float64)

    decimated, meta = decimate_normal_signal(raw_dc, b=b, q=4, edge_discard_out_samples=150)

    assert np.allclose(decimated, c_val, atol=1e-6)
    assert meta["final_usable_samples"] == (48000 // 4) - 300


def test_sinusoidal_passband_fidelity():
    """Verify passband sinusoids (1 kHz, 2.5 kHz) are preserved with negligible amplitude error (< 0.05 dB)."""
    b = design_kaiser_fir_filter()
    t_raw = np.arange(48000) / FS_NORMAL_RAW

    for freq in [1000.0, 2500.0]:
        sig_raw = np.sin(2.0 * np.pi * freq * t_raw)
        decimated, _ = decimate_normal_signal(sig_raw, b=b, q=4, edge_discard_out_samples=200)

        rms_in = 1.0 / np.sqrt(2.0)
        rms_out = np.sqrt(np.mean(decimated**2))

        amp_error_db = 20.0 * np.log10(rms_out / rms_in)
        assert abs(amp_error_db) < 0.05, f"Passband amplitude error {amp_error_db:.4f} dB exceeded at {freq} Hz"


def test_sinusoidal_stopband_attenuation():
    """Verify out-of-band sinusoids (8 kHz, 10 kHz) are attenuated by >= 80 dB."""
    b = design_kaiser_fir_filter()
    t_raw = np.arange(48000) / FS_NORMAL_RAW

    for freq in [8000.0, 10000.0]:
        sig_raw = np.sin(2.0 * np.pi * freq * t_raw)
        decimated, _ = decimate_normal_signal(sig_raw, b=b, q=4, edge_discard_out_samples=200)

        rms_in = 1.0 / np.sqrt(2.0)
        rms_out = np.sqrt(np.mean(decimated**2))

        attenuation_db = -20.0 * np.log10(max(rms_out, 1e-12) / rms_in)
        assert attenuation_db >= 80.0, f"Stopband attenuation {attenuation_db:.2f} dB below 80 dB at {freq} Hz"


def test_aliasing_suppression():
    """Verify that an out-of-band 7 kHz tone (which would alias into 5 kHz) is fully suppressed."""
    b = design_kaiser_fir_filter()
    t_raw = np.arange(48000) / FS_NORMAL_RAW
    sig_7k = np.sin(2.0 * np.pi * 7000.0 * t_raw)

    # 1. Unfiltered naive decimation by 4 creates strong 5 kHz alias
    naive_dec = sig_7k[::4]
    naive_rms = np.sqrt(np.mean(naive_dec**2))
    assert naive_rms > 0.6  # strong alias present

    # 2. Filtered decimation suppresses the tone completely
    filtered_dec, _ = decimate_normal_signal(sig_7k, b=b, q=4, edge_discard_out_samples=150)
    filtered_rms = np.sqrt(np.mean(filtered_dec**2))
    suppression_db = 20.0 * np.log10(naive_rms / max(filtered_rms, 1e-12))

    assert suppression_db >= 80.0, f"Aliasing suppression was only {suppression_db:.2f} dB (expected >= 80 dB)"


def test_edge_handling_and_length():
    """Verify that edge discard parameters precisely control output sample counts for both cohorts."""
    b_48 = design_kaiser_fir_filter()
    b_12 = design_matching_12k_filter()

    raw_48 = np.random.randn(24000)
    raw_12 = np.random.randn(12000)

    # Normal 48k: 24,000 / 4 = 6,000 -> discard 150 each end = 5,700
    dec_norm, meta_norm = decimate_normal_signal(raw_48, b=b_48, q=4, edge_discard_out_samples=150)
    assert len(dec_norm) == 5700
    assert meta_norm["edge_discard_out_samples"] == 150

    # Fault 12k: 12,000 -> discard 150 each end = 11,700
    filt_fault, meta_fault = filter_fault_signal(raw_12, b=b_12, edge_discard_out_samples=150)
    assert len(filt_fault) == 11700
    assert meta_fault["edge_discard_out_samples"] == 150


def test_non_finite_signal_rejection():
    """Verify signals with NaN or Inf are rejected in both pipelines."""
    raw_nan = np.array([1.0, 2.0, np.nan, 4.0] * 1000)
    with pytest.raises(ValueError, match="NaN or Inf"):
        decimate_normal_signal(raw_nan)

    with pytest.raises(ValueError, match="NaN or Inf"):
        filter_fault_signal(raw_nan)


def test_window_capacity_calculation():
    """Verify window capacity arithmetic across 2048, 4096, 8192 sample lengths."""
    cap = calculate_recording_window_capacity(122880, sampling_rate_hz=12000, edge_discard_samples=0)
    assert cap["capacities"]["w_2048"]["complete_windows"] == 60
    assert cap["capacities"]["w_4096"]["complete_windows"] == 30
    assert cap["capacities"]["w_8192"]["complete_windows"] == 15

    cap_edge = calculate_recording_window_capacity(122880, sampling_rate_hz=12000, edge_discard_samples=150)
    assert cap_edge["usable_samples"] == 122580
    assert cap_edge["capacities"]["w_4096"]["complete_windows"] == 29
    assert cap_edge["capacities"]["w_4096"]["discarded_remainder_samples"] == 3796


def test_decimation_reproducibility():
    """Verify identical raw inputs produce identical deterministic float outputs."""
    b_48 = design_kaiser_fir_filter()
    b_12 = design_matching_12k_filter()
    rng = np.random.default_rng(12345)
    raw = rng.standard_normal(10000)

    out1, _ = decimate_normal_signal(raw, b=b_48, q=4, edge_discard_out_samples=50)
    out2, _ = decimate_normal_signal(raw, b=b_48, q=4, edge_discard_out_samples=50)
    assert np.array_equal(out1, out2)

    out1_f, _ = filter_fault_signal(raw, b=b_12, edge_discard_out_samples=50)
    out2_f, _ = filter_fault_signal(raw, b=b_12, edge_discard_out_samples=50)
    assert np.array_equal(out1_f, out2_f)
