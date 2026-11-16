"""
CWRU Bearing Data Center feature engineering and feature dataset generation module.
Implements the versioned feature schema: cwru_time_freq_16feat_v1.

Extracts 16 vibration features (8 time-domain, 8 frequency- & envelope-domain)
over non-overlapping 4,096-sample windows across all 56 harmonized CWRU recordings.

LEGAL & SCIENTIFIC BOUNDARIES:
- Operates strictly on the frozen CWRU preprocessing baseline (data/processed/cwru_bearing/v1/).
- Evaluates spectral features strictly in the approved 0–5,000 Hz passband.
- Windows are non-overlapping continuous time slices, NOT statistically independent experiments.
- Generates reproducible, machine-readable CSV and JSON feature manifests.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal, stats

logger = logging.getLogger(__name__)

# Pipeline & Schema Constants
FEATURE_SCHEMA_ID = "cwru_time_freq_16feat_v1"
FEATURE_SCHEMA_VERSION = "1.0.0"
PREPROCESSING_VERSION = "cwru_cohort_harmonization_v1"

# Signal & Window Parameters
FS_TARGET = 12000  # Hz
WINDOW_LENGTH_SAMPLES = 4096
WINDOW_STRIDE_SAMPLES = 4096
WINDOW_DURATION_SECONDS = WINDOW_LENGTH_SAMPLES / FS_TARGET  # 0.341333... s

# Frequency Domain Limits
FEATURE_FREQ_MAX_HZ = 5000.0  # Approved passband boundary
RESONANCE_BAND_LOW_HZ = 2000.0
RESONANCE_BAND_HIGH_HZ = 5000.0
HFR_BAND_LOW_HZ = 2500.0
HFR_BAND_HIGH_HZ = 4800.0

# Envelope Filter Specifications (101-tap Kaiser FIR Bandpass 2000-4800 Hz)
ENV_FILTER_TAPS = 101
ENV_BANDPASS_LOW_HZ = 2000.0
ENV_BANDPASS_HIGH_HZ = 4800.0
ENV_FILTER_BETA = 7.0
ENV_EXTRA_EDGE_DISCARD_SAMPLES = 150  # Additional edge margin for envelope filter settling

# SKF 6205-2RS JEM Bearing Geometry Multipliers
# Pitch diameter Dp = 39.04 mm, Ball diameter d = 7.94 mm, n = 9 balls, contact angle = 0 deg
BPFO_MULTIPLIER = 3.5848
BPFI_MULTIPLIER = 5.4152
BSF_MULTIPLIER = 2.3560
TWO_BSF_MULTIPLIER = 2.0 * BSF_MULTIPLIER  # 4.7120
FTF_MULTIPLIER = 0.3983  # Fundamental train frequency (cage) - documented, not an output feature

EPSILON = 1e-12

TIME_DOMAIN_FEATURE_NAMES = [
    "de_rms",
    "de_peak_to_peak",
    "de_kurtosis",
    "de_skewness",
    "de_crest_factor",
    "de_shape_factor",
    "de_impulse_factor",
    "de_margin_factor",
]

FREQ_ENVELOPE_FEATURE_NAMES = [
    "spectral_centroid",
    "spectral_spread",
    "resonance_band_magnitude_kurtosis",
    "bpfo_envelope_power",
    "bpfi_envelope_power",
    "two_bsf_envelope_power",
    "shaft_harmonics_ratio",
    "high_freq_resonance_ratio",
]

ALL_FEATURE_NAMES = TIME_DOMAIN_FEATURE_NAMES + FREQ_ENVELOPE_FEATURE_NAMES


def design_envelope_bandpass_filter(
    numtaps: int = ENV_FILTER_TAPS,
    low_hz: float = ENV_BANDPASS_LOW_HZ,
    high_hz: float = ENV_BANDPASS_HIGH_HZ,
    beta: float = ENV_FILTER_BETA,
    fs: int = FS_TARGET,
) -> np.ndarray:
    """
    Designs a linear-phase Kaiser-window FIR bandpass filter for bearing resonance demodulation.
    """
    if numtaps % 2 == 0:
        raise ValueError(f"numtaps must be odd for symmetric linear-phase FIR, got {numtaps}")
    b = signal.firwin(
        numtaps,
        [low_hz, high_hz],
        pass_zero="bandpass",
        window=("kaiser", beta),
        fs=fs,
    )
    # Normalize by center-band gain
    w, h = signal.freqz(b, [1.0], worN=[(low_hz + high_hz) / 2.0], fs=fs)
    center_gain = np.abs(h[0])
    if center_gain > 0:
        b = b / center_gain
    return b


def extract_continuous_envelope(
    x: np.ndarray,
    b_bp: Optional[np.ndarray] = None,
    fs: int = FS_TARGET,
) -> np.ndarray:
    """
    Applies the resonance bandpass filter to the continuous preprocessed signal
    and extracts the zero-mean Hilbert analytic envelope.
    """
    if b_bp is None:
        b_bp = design_envelope_bandpass_filter(fs=fs)

    padlen = min(3 * len(b_bp), len(x) - 1)
    # Zero-phase forward-backward filtering to ensure zero group delay
    x_bp = signal.filtfilt(b_bp, [1.0], x, method="pad", padtype="odd", padlen=padlen)
    # Analytic signal via Hilbert transform
    analytic_signal = signal.hilbert(x_bp)
    env = np.abs(analytic_signal)
    # Remove DC baseline from envelope
    env_zero_mean = env - np.mean(env)
    return env_zero_mean


def compute_characteristic_frequencies(
    nominal_rpm: float,
    measured_rpm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Calculates shaft speed and SKF 6205 characteristic defect frequencies.
    Prefers measured RPM when available; falls back to nominal catalogue RPM.
    """
    if measured_rpm is not None and np.isfinite(measured_rpm) and measured_rpm > 0:
        effective_rpm = float(measured_rpm)
        rpm_source = "MATLAB_VARIABLE"
    else:
        effective_rpm = float(nominal_rpm)
        rpm_source = "NOMINAL_CATALOGUE"

    fr = effective_rpm / 60.0
    bpfo = BPFO_MULTIPLIER * fr
    bpfi = BPFI_MULTIPLIER * fr
    two_bsf = TWO_BSF_MULTIPLIER * fr
    ftf = FTF_MULTIPLIER * fr

    return {
        "effective_rpm": effective_rpm,
        "rpm_source": rpm_source,
        "shaft_frequency_hz": fr,
        "bpfo_hz": bpfo,
        "bpfi_hz": bpfi,
        "two_bsf_hz": two_bsf,
        "ftf_hz": ftf,
    }


def derive_specimen_group(
    class_label: str,
    defect_diameter: str,
    outer_race_orientation: str,
) -> str:
    """
    Derives an explicit grouping identifier with experimental provenance for specimens
    tested across multiple loads, avoiding fabricated physical asset IDs.
    """
    if class_label == "Normal":
        return "NORMAL_BASELINE"
    elif class_label == "Inner Race":
        return f"IR_{defect_diameter}"
    elif class_label == "Ball":
        return f"BALL_{defect_diameter}"
    elif class_label == "Outer Race":
        loc_str = outer_race_orientation if outer_race_orientation not in ("N/A", "None", None) else "Centered"
        return f"OR_{defect_diameter}_{loc_str}"
    return "UNKNOWN"


def extract_time_domain_features(x: np.ndarray) -> Dict[str, float]:
    """
    Extracts 8 statistical time-domain features from vibration window x[n].
    Handles zero denominators and near-constant signals gracefully.
    """
    n = len(x)
    if n == 0:
        raise ValueError("Cannot extract features from empty window")

    # 1. RMS
    rms = float(np.sqrt(np.mean(x**2)))

    # 2. Peak-to-Peak
    p2p = float(np.ptp(x))

    # Variance and standard deviation
    mean_val = float(np.mean(x))
    var_val = float(np.var(x))
    std_val = float(np.std(x))

    # 3. Pearson Kurtosis (Gaussian = 3.0, biased sample estimator)
    if var_val < EPSILON:
        kurt = 3.0
        skew = 0.0
    else:
        kurt = float(stats.kurtosis(x, fisher=False, bias=True))
        skew = float(stats.skew(x, bias=True))

    abs_x = np.abs(x)
    mean_abs = float(np.mean(abs_x))
    max_abs = float(np.max(abs_x))

    # 5. Crest Factor
    crest = max_abs / (rms + EPSILON)

    # 6. Shape Factor
    shape = rms / (mean_abs + EPSILON)

    # 7. Impulse Factor
    impulse = max_abs / (mean_abs + EPSILON)

    # 8. Margin Factor
    mean_sqrt_abs = float(np.mean(np.sqrt(abs_x)))
    margin = max_abs / ((mean_sqrt_abs**2) + EPSILON)

    return {
        "de_rms": rms,
        "de_peak_to_peak": p2p,
        "de_kurtosis": kurt,
        "de_skewness": skew,
        "de_crest_factor": crest,
        "de_shape_factor": shape,
        "de_impulse_factor": impulse,
        "de_margin_factor": margin,
    }


def extract_freq_envelope_features(
    w_x: np.ndarray,
    w_env: np.ndarray,
    shaft_freq_hz: float,
    bpfo_hz: float,
    bpfi_hz: float,
    two_bsf_hz: float,
    fs: int = FS_TARGET,
    f_max_hz: float = FEATURE_FREQ_MAX_HZ,
) -> Dict[str, float]:
    """
    Extracts 8 frequency- and envelope-domain features from signal window w_x and envelope window w_env.
    All spectral integrations are strictly bounded to f <= 5,000 Hz.
    """
    n = len(w_x)
    df = fs / n
    freqs = np.fft.rfftfreq(n, 1.0 / fs)

    # One-sided FFT of direct vibration signal
    X = np.fft.rfft(w_x)
    P_x = np.abs(X)**2  # Direct power spectrum (arbitrary scaling, normalized by total)

    # Approved feature band: 0 to 5,000 Hz
    m_5k = (freqs >= 0.0) & (freqs <= f_max_hz)
    f_5k = freqs[m_5k]
    P_5k = P_x[m_5k]
    P_tot_5k = float(np.sum(P_5k))

    if P_tot_5k < EPSILON:
        centroid = 0.0
        spread = 0.0
        shaft_ratio = 0.0
        hfr_ratio = 0.0
    else:
        # 9. Spectral Centroid
        centroid = float(np.sum(f_5k * P_5k) / P_tot_5k)

        # 10. Spectral Spread
        spread = float(np.sqrt(np.sum(((f_5k - centroid)**2) * P_5k) / P_tot_5k))

    # 11. Resonance Band Magnitude Kurtosis (2,000 - 5,000 Hz)
    m_res = (freqs >= RESONANCE_BAND_LOW_HZ) & (freqs <= RESONANCE_BAND_HIGH_HZ)
    mag_res = np.abs(X[m_res])
    if len(mag_res) == 0 or np.var(mag_res) < EPSILON:
        mag_kurt = 3.0
    else:
        mag_kurt = float(stats.kurtosis(mag_res, fisher=False, bias=True))

    # Envelope Power Spectrum
    E = np.fft.rfft(w_env)
    P_env = np.abs(E)**2

    def compute_band_power(P_spec: np.ndarray, fc: float) -> float:
        """Integrates spectral power across a tracking band around fc."""
        half_bw = max(1.5 * df, 0.02 * fc)
        band_mask = (freqs >= (fc - half_bw)) & (freqs <= (fc + half_bw))
        return float(np.sum(P_spec[band_mask]))

    # 12. BPFO Envelope Power
    bpfo_power = compute_band_power(P_env, bpfo_hz)

    # 13. BPFI Envelope Power
    bpfi_power = compute_band_power(P_env, bpfi_hz)

    # 14. 2xBSF Envelope Power
    two_bsf_power = compute_band_power(P_env, two_bsf_hz)

    # 15. Shaft Harmonics Ratio (1X, 2X, 3X on direct vibration spectrum)
    shaft_power = (
        compute_band_power(P_x, shaft_freq_hz)
        + compute_band_power(P_x, 2.0 * shaft_freq_hz)
        + compute_band_power(P_x, 3.0 * shaft_freq_hz)
    )
    shaft_ratio = float(shaft_power / (P_tot_5k + EPSILON))

    # 16. High-Frequency Resonance Ratio (2,500 - 4,800 Hz)
    m_hfr = (freqs >= HFR_BAND_LOW_HZ) & (freqs <= HFR_BAND_HIGH_HZ)
    hfr_power = float(np.sum(P_x[m_hfr]))
    hfr_ratio = float(hfr_power / (P_tot_5k + EPSILON))

    return {
        "spectral_centroid": centroid,
        "spectral_spread": spread,
        "resonance_band_magnitude_kurtosis": mag_kurt,
        "bpfo_envelope_power": bpfo_power,
        "bpfi_envelope_power": bpfi_power,
        "two_bsf_envelope_power": two_bsf_power,
        "shaft_harmonics_ratio": shaft_ratio,
        "high_freq_resonance_ratio": hfr_ratio,
    }


def extract_recording_features(
    x_preprocessed: np.ndarray,
    rec_meta: Dict[str, Any],
    window_length: int = WINDOW_LENGTH_SAMPLES,
    stride: int = WINDOW_STRIDE_SAMPLES,
    extra_edge_discard: int = ENV_EXTRA_EDGE_DISCARD_SAMPLES,
    fs: int = FS_TARGET,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Extracts all 16 features across non-overlapping windows for a single preprocessed recording.
    Applies continuous envelope filtering and strict edge transient exclusion.
    """
    total_samples = len(x_preprocessed)
    # Extra edge discard for envelope filter settling
    start_offset = extra_edge_discard
    end_offset = total_samples - extra_edge_discard
    valid_len = end_offset - start_offset

    if valid_len < window_length:
        raise ValueError(
            f"Recording {rec_meta.get('recording_id')} too short: {valid_len} usable samples < window length {window_length}"
        )

    # Extract continuous envelope across the preprocessed array
    b_bp = design_envelope_bandpass_filter(fs=fs)
    env_continuous = extract_continuous_envelope(x_preprocessed, b_bp=b_bp, fs=fs)

    # Compute characteristic frequencies
    rpm_info = compute_characteristic_frequencies(
        nominal_rpm=rec_meta["nominal_rpm"],
        measured_rpm=rec_meta.get("measured_rpm"),
    )

    specimen_group = derive_specimen_group(
        class_label=rec_meta["class_label"],
        defect_diameter=rec_meta["defect_diameter"],
        outer_race_orientation=rec_meta.get("outer_race_orientation", "N/A"),
    )

    n_windows = valid_len // stride
    feature_rows = []

    for w_idx in range(n_windows):
        w_start = start_offset + (w_idx * stride)
        w_end = w_start + window_length

        w_x = x_preprocessed[w_start:w_end]
        w_env = env_continuous[w_start:w_end]

        t_feats = extract_time_domain_features(w_x)
        f_feats = extract_freq_envelope_features(
            w_x=w_x,
            w_env=w_env,
            shaft_freq_hz=rpm_info["shaft_frequency_hz"],
            bpfo_hz=rpm_info["bpfo_hz"],
            bpfi_hz=rpm_info["bpfi_hz"],
            two_bsf_hz=rpm_info["two_bsf_hz"],
            fs=fs,
        )

        row = {
            # Identification & Source
            "recording_id": str(rec_meta["recording_id"]),
            "source_file": rec_meta["original_filename"],
            "class_label": rec_meta["class_label"],
            "defect_type": rec_meta["class_label"],
            "defect_diameter": str(rec_meta["defect_diameter"]),
            "outer_race_orientation": str(rec_meta.get("outer_race_orientation", "N/A")),
            "motor_load_hp": int(rec_meta["motor_load_hp"]),
            "nominal_rpm": int(rec_meta["nominal_rpm"]),
            "measured_rpm": float(rec_meta["measured_rpm"]) if rec_meta.get("measured_rpm") is not None else None,
            "rpm_source": rpm_info["rpm_source"],
            # Window Spatial & Temporal Offsets
            "window_index": int(w_idx),
            "window_start_sample": int(w_start),
            "window_end_sample": int(w_end),
            "window_duration_seconds": float(WINDOW_DURATION_SECONDS),
            # Pipeline Provenance
            "model_input_sampling_rate_hz": int(fs),
            "preprocessing_pipeline_version": PREPROCESSING_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_ID,
            "derived_specimen_group": specimen_group,
            # Features
            **t_feats,
            **f_feats,
        }
        feature_rows.append(row)

    rec_stats = {
        "recording_id": rec_meta["recording_id"],
        "preprocessed_samples": total_samples,
        "valid_samples_after_env_edge": valid_len,
        "windows_extracted": n_windows,
        "remainder_samples": valid_len % stride,
        "effective_rpm": rpm_info["effective_rpm"],
        "rpm_source": rpm_info["rpm_source"],
    }
    return feature_rows, rec_stats


def compute_suggested_sample_weights(
    feature_rows: List[Dict[str, Any]],
) -> List[float]:
    """
    Computes sample weights countering both recording-length and class imbalance:
      w_raw(i, j) = 1 / (K_i * N_recordings_in_class)
    Normalized such that sum(w) = N_total_windows and mean(w) = 1.0.
    """
    total_windows = len(feature_rows)
    if total_windows == 0:
        return []

    # Count windows per recording and recordings per class
    recs_in_class: Dict[str, set] = {}
    windows_per_rec: Dict[str, int] = {}

    for r in feature_rows:
        cl = r["class_label"]
        rid = r["recording_id"]
        recs_in_class.setdefault(cl, set()).add(rid)
        windows_per_rec[rid] = windows_per_rec.get(rid, 0) + 1

    n_classes = len(recs_in_class)
    norm_factor = total_windows / float(n_classes)

    weights = []
    for r in feature_rows:
        cl = r["class_label"]
        rid = r["recording_id"]
        k_i = windows_per_rec[rid]
        n_recs_class = len(recs_in_class[cl])

        w_raw = 1.0 / (k_i * n_recs_class)
        w_norm = float(w_raw * norm_factor)
        weights.append(w_norm)

    return weights


def build_cwru_feature_dataset(
    processed_dir: Path = Path("data/processed/cwru_bearing/v1"),
    output_dir: Path = Path("data/processed/cwru_bearing/features/v1"),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Extracts features for all 56 recordings and outputs cwru_features_v1.csv and cwru_features_manifest.json.
    """
    manifest_path = processed_dir / "cwru_processed_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Processed manifest not found at {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        proc_manifest = json.load(f)

    start_time = datetime.now(timezone.utc)
    all_feature_rows: List[Dict[str, Any]] = []
    per_rec_stats: List[Dict[str, Any]] = []

    recordings = proc_manifest["recordings"]
    logger.info(f"Extracting features from {len(recordings)} preprocessed recordings...")

    for rec in recordings:
        arr_path = Path(rec["processed_file_path"])
        if not arr_path.exists():
            raise FileNotFoundError(f"Processed array missing: {arr_path}")

        x = np.load(arr_path)
        rows, stats_dict = extract_recording_features(x, rec)
        all_feature_rows.extend(rows)
        per_rec_stats.append(stats_dict)

    # Compute suggested sample weights
    weights = compute_suggested_sample_weights(all_feature_rows)
    for r, w in zip(all_feature_rows, weights):
        r["suggested_sample_weight"] = round(w, 8)

    df = pd.DataFrame(all_feature_rows)

    # Verify no NaN or Inf in feature columns
    for col in ALL_FEATURE_NAMES:
        if not np.all(np.isfinite(df[col])):
            raise ValueError(f"Feature column {col} contains non-finite values!")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "cwru_features_v1.csv"
    df.to_csv(csv_path, index=False)

    end_time = datetime.now(timezone.utc)
    duration_s = (end_time - start_time).total_seconds()

    # Generate Feature Manifest
    class_counts = df["class_label"].value_counts().to_dict()
    specimen_counts = df["derived_specimen_group"].value_counts().to_dict()

    feature_manifest = {
        "manifest_version": "1.0.0",
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "preprocessing_pipeline_version": PREPROCESSING_VERSION,
        "source_manifest_path": str(manifest_path),
        "source_manifest_generated_at": proc_manifest.get("generated_at"),
        "generation_timestamp": end_time.isoformat(),
        "generation_duration_seconds": round(duration_s, 4),
        "target_sampling_rate_hz": FS_TARGET,
        "window_length_samples": WINDOW_LENGTH_SAMPLES,
        "window_stride_samples": WINDOW_STRIDE_SAMPLES,
        "window_duration_seconds": round(WINDOW_DURATION_SECONDS, 6),
        "extra_edge_discard_samples_each_end": ENV_EXTRA_EDGE_DISCARD_SAMPLES,
        "envelope_filter": {
            "type": "Kaiser FIR Bandpass",
            "taps": ENV_FILTER_TAPS,
            "passband_hz": [ENV_BANDPASS_LOW_HZ, ENV_BANDPASS_HIGH_HZ],
            "beta": ENV_FILTER_BETA,
            "demodulation": "Hilbert analytic envelope (zero-mean)",
        },
        "bearing_geometry": {
            "bearing_model": "SKF 6205-2RS JEM",
            "bpfo_multiplier": BPFO_MULTIPLIER,
            "bpfi_multiplier": BPFI_MULTIPLIER,
            "two_bsf_multiplier": TWO_BSF_MULTIPLIER,
            "ftf_multiplier": FTF_MULTIPLIER,
        },
        "feature_domain_limits": {
            "spectral_upper_limit_hz": FEATURE_FREQ_MAX_HZ,
            "resonance_band_hz": [RESONANCE_BAND_LOW_HZ, RESONANCE_BAND_HIGH_HZ],
            "high_freq_resonance_band_hz": [HFR_BAND_LOW_HZ, HFR_BAND_HIGH_HZ],
        },
        "dataset_statistics": {
            "total_recordings_processed": len(recordings),
            "total_windows_extracted": len(df),
            "total_feature_columns": len(ALL_FEATURE_NAMES),
            "total_metadata_columns": len(df.columns) - len(ALL_FEATURE_NAMES),
            "class_distribution_windows": class_counts,
            "specimen_group_distribution_windows": specimen_counts,
        },
        "feature_definitions": {
            name: {
                "type": "time_domain" if name in TIME_DOMAIN_FEATURE_NAMES else "frequency_envelope",
                "units": "g" if name in ["de_rms", "de_peak_to_peak"] else "ratio/index",
            }
            for name in ALL_FEATURE_NAMES
        },
        "per_recording_stats": per_rec_stats,
    }

    manifest_out_path = output_dir / "cwru_features_manifest.json"
    with open(manifest_out_path, "w", encoding="utf-8") as f:
        json.dump(feature_manifest, f, indent=2)

    logger.info(
        f"Feature dataset generated successfully: {len(df)} windows saved to {csv_path} and {manifest_out_path}"
    )
    return df, feature_manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    df, manifest = build_cwru_feature_dataset()
    print("\n" + "=" * 80)
    print(" CWRU FEATURE DATASET GENERATION SUMMARY (STAGE 3B.2)")
    print("=" * 80)
    print(f"Feature Schema:       {manifest['feature_schema_id']}")
    print(f"Total Rows (Windows): {manifest['dataset_statistics']['total_windows_extracted']:,}")
    print(f"Total Features:       {manifest['dataset_statistics']['total_feature_columns']} (8 Time + 8 Freq/Env)")
    print(f"Sampling Rate:        {manifest['target_sampling_rate_hz']} Hz")
    print(f"Window Length:        {manifest['window_length_samples']} samples ({manifest['window_duration_seconds']:.4f} s)")
    print("-" * 80)
    print("Class Distribution:")
    for cl, cnt in manifest["dataset_statistics"]["class_distribution_windows"].items():
        pct = (cnt / len(df)) * 100
        print(f"  {cl:12}: {cnt:5d} windows ({pct:5.2f}%)")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
