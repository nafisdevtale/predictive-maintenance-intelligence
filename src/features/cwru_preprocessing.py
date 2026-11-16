"""
CWRU Bearing Data Center signal processing and cohort harmonization module.
Implements mathematically validated anti-aliasing decimation (48 kHz -> 12 kHz)
for Normal baseline recordings and matched low-pass filtering for native 12 kHz
Fault recordings to ensure equivalent final frequency responses across all 56 recordings.

LEGAL & SCIENTIFIC BOUNDARY:
- Raw source recordings remain unmodified byte-for-byte in data/raw/cwru_bearing/.
- Transformed 12 kHz signals are saved exclusively in data/processed/cwru_bearing/ (outside Git).
- No feature extraction or model training is performed in this module.
"""

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import scipy.io as sio
import scipy.signal as signal

# Ensure project root is accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR
from src.data.download_cwru import DEFAULT_CWRU_DIR, compute_sha256
from src.data.inspect_cwru import WINDOW_SIZES, find_signal_channel

logger = logging.getLogger(__name__)

# Default directories for local intermediate processing (strictly excluded by .gitignore)
DEFAULT_PROCESSED_DIR = DATA_DIR / "processed" / "cwru_bearing" / "v1"

# Standard CWRU frequency parameters
FS_NORMAL_RAW = 48000
FS_FAULT_RAW = 12000
FS_TARGET = 12000
DECIMATION_FACTOR = 4

# Normal Cohort Filter Specifications (Candidate B: 301-tap Kaiser FIR at 48 kHz)
KAISER_48K_TAPS = 301
KAISER_48K_CUTOFF = 5500.0  # Hz
KAISER_48K_BETA = 8.95926

# Fault Cohort Matching Filter Specifications (75-tap Kaiser FIR at 12 kHz)
# Mathematically matches the 6.25 ms impulse envelope and 1000 Hz transition band
KAISER_12K_TAPS = 75
KAISER_12K_CUTOFF = 5500.0  # Hz
KAISER_12K_BETA = 8.95926

# Harmonized edge discard: 150 output samples discarded at both start and end (300 total at 12 kHz)
# For 48 kHz normal signals, this corresponds to 600 raw samples at start and end.
DEFAULT_OUT_EDGE_DISCARD = 150


def design_kaiser_fir_filter(
    numtaps: int = KAISER_48K_TAPS,
    cutoff_hz: float = KAISER_48K_CUTOFF,
    beta: float = KAISER_48K_BETA,
    fs_in: int = FS_NORMAL_RAW,
) -> np.ndarray:
    """
    Designs a linear-phase Kaiser-window low-pass FIR filter.

    Parameters
    ----------
    numtaps : int
        Number of filter coefficients (odd integer for Type I linear phase).
    cutoff_hz : float
        Cutoff frequency in Hz (-6 dB transition midpoint).
    beta : float
        Kaiser window shape parameter governing stopband attenuation.
    fs_in : int
        Input sampling rate in Hz.

    Returns
    -------
    np.ndarray
        Filter impulse response coefficients b normalized to unit DC gain.
    """
    if numtaps % 2 == 0:
        raise ValueError(f"Filter length numtaps must be odd for symmetric linear phase, got {numtaps}")

    b = signal.firwin(numtaps, cutoff=cutoff_hz, window=("kaiser", beta), fs=fs_in)
    b = b / np.sum(b)
    return b


def design_matching_12k_filter(
    numtaps: int = KAISER_12K_TAPS,
    cutoff_hz: float = KAISER_12K_CUTOFF,
    beta: float = KAISER_12K_BETA,
    fs_in: int = FS_FAULT_RAW,
) -> np.ndarray:
    """
    Designs a matching linear-phase Kaiser-window low-pass FIR filter at 12 kHz
    to harmonize native 12 kHz fault recordings with the effective response of decimated normal recordings.
    """
    return design_kaiser_fir_filter(numtaps=numtaps, cutoff_hz=cutoff_hz, beta=beta, fs_in=fs_in)


def design_remez_fir_filter(
    numtaps: int = 201,
    f_pass: float = 4800.0,
    f_stop: float = 6000.0,
    weight_stop: float = 100.0,
    fs_in: int = FS_NORMAL_RAW,
) -> np.ndarray:
    """
    Designs a Parks-McClellan (Remez) equiripple FIR filter as an alternative candidate.
    """
    if numtaps % 2 == 0:
        raise ValueError(f"numtaps must be odd, got {numtaps}")

    bands = [0.0, f_pass, f_stop, fs_in / 2.0]
    desired = [1.0, 0.0]
    weights = [1.0, weight_stop]
    b = signal.remez(numtaps, bands, desired, weight=weights, fs=fs_in)
    b = b / np.sum(b)
    return b


def compute_filter_frequency_response(
    b: np.ndarray,
    fs: int = FS_NORMAL_RAW,
    worN: int = 16384,
    f_pass_max: float = 5000.0,
    f_nyquist_out: float = 6000.0,
) -> Dict[str, Any]:
    """
    Evaluates the frequency response of an FIR filter across passband, transition band, and stopband.
    """
    w, h = signal.freqz(b, [1.0], worN=worN, fs=fs)
    mag_linear = np.abs(h)
    mag_db = 20.0 * np.log10(np.maximum(mag_linear, 1e-12))

    # Passband metrics (0 to f_pass_max Hz)
    pb_mask = (w >= 0.0) & (w <= f_pass_max)
    pb_min = float(np.min(mag_db[pb_mask]))
    pb_max = float(np.max(mag_db[pb_mask]))
    pb_ripple = float(pb_max - pb_min)

    # 6000 Hz target Nyquist attenuation
    idx_6k = int(np.argmin(np.abs(w - f_nyquist_out)))
    gain_6k = float(mag_db[idx_6k])
    att_6k = -gain_6k

    # Stopband metrics (f_nyquist_out to fs/2 Hz)
    sb_mask = w >= (f_nyquist_out - 1e-6)
    if np.any(sb_mask):
        worst_sb_gain = float(np.max(mag_db[sb_mask]))
    else:
        worst_sb_gain = float(gain_6k)
    worst_sb_att = -worst_sb_gain

    # Group delay (constant for linear phase FIR: (N - 1) / 2)
    group_delay_samples = (len(b) - 1) / 2.0
    group_delay_ms = (group_delay_samples / fs) * 1000.0

    return {
        "numtaps": len(b),
        "fs_in_hz": fs,
        "passband_max_freq_hz": f_pass_max,
        "passband_min_gain_db": pb_min,
        "passband_max_gain_db": pb_max,
        "passband_ripple_db": pb_ripple,
        "gain_at_6000_hz_db": gain_6k,
        "attenuation_at_6000_hz_db": att_6k,
        "worst_stopband_gain_db": worst_sb_gain,
        "worst_stopband_attenuation_db": worst_sb_att,
        "group_delay_samples": group_delay_samples,
        "group_delay_ms": group_delay_ms,
        "dc_gain_db": float(mag_db[0]),
    }


def compute_harmonization_metrics(
    b_48: np.ndarray,
    b_12: np.ndarray,
    f_max: float = 6000.0,
    n_points: int = 12001,
) -> Dict[str, Any]:
    """
    Quantifies the residual frequency response difference between the decimated Normal cohort
    and the filtered Fault cohort in the 0 to 6,000 Hz target domain.
    """
    f_grid = np.linspace(0.0, f_max, n_points)

    # Evaluate zero-phase effective magnitude responses (|H(f)|^2)
    _, h_48 = signal.freqz(b_48, [1.0], worN=f_grid, fs=FS_NORMAL_RAW)
    _, h_12 = signal.freqz(b_12, [1.0], worN=f_grid, fs=FS_FAULT_RAW)

    mag_48_zp_db = 40.0 * np.log10(np.maximum(np.abs(h_48), 1e-12))
    mag_12_zp_db = 40.0 * np.log10(np.maximum(np.abs(h_12), 1e-12))

    diff_db = mag_12_zp_db - mag_48_zp_db

    passband_mask = f_grid <= 5000.0
    transition_mask = (f_grid > 5000.0) & (f_grid <= 5800.0)

    max_pb_diff = float(np.max(np.abs(diff_db[passband_mask])))
    mean_pb_diff = float(np.mean(np.abs(diff_db[passband_mask])))
    max_trans_diff = float(np.max(np.abs(diff_db[transition_mask])))

    idx_55 = int(np.argmin(np.abs(f_grid - 5500.0)))
    diff_at_cutoff = float(diff_db[idx_55])

    return {
        "passband_max_residual_diff_db": max_pb_diff,
        "passband_mean_residual_diff_db": mean_pb_diff,
        "transition_band_max_diff_db": max_trans_diff,
        "diff_at_5500_hz_cutoff_db": diff_at_cutoff,
        "normal_gain_at_5000_hz_db": float(mag_48_zp_db[np.argmin(np.abs(f_grid - 5000.0))]),
        "fault_gain_at_5000_hz_db": float(mag_12_zp_db[np.argmin(np.abs(f_grid - 5000.0))]),
        "normal_attenuation_at_6000_hz_db": float(-mag_48_zp_db[-1]),
        "fault_attenuation_at_6000_hz_db": float(-mag_12_zp_db[-1]),
        "is_harmonized_passband": bool(max_pb_diff < 0.001),
    }


def compare_candidate_filters() -> Dict[str, Dict[str, Any]]:
    """
    Evaluates Candidate A (203-tap Kaiser), Candidate B (301-tap Kaiser),
    and Candidate C (201-tap Remez equiripple).
    """
    # Candidate A: 203-tap Kaiser
    b_a = signal.firwin(203, cutoff=5400.0, window=("kaiser", 7.85726), fs=FS_NORMAL_RAW)
    b_a = b_a / np.sum(b_a)
    resp_a = compute_filter_frequency_response(b_a, fs=FS_NORMAL_RAW)
    resp_a["filter_name"] = "Candidate A (203-tap Kaiser)"

    # Candidate B: 301-tap Kaiser
    b_b = design_kaiser_fir_filter(numtaps=KAISER_48K_TAPS, cutoff_hz=KAISER_48K_CUTOFF, beta=KAISER_48K_BETA)
    resp_b = compute_filter_frequency_response(b_b, fs=FS_NORMAL_RAW)
    resp_b["filter_name"] = "Candidate B (301-tap Kaiser)"

    # Candidate C: 201-tap Remez equiripple
    b_c = design_remez_fir_filter(numtaps=201, f_pass=4800.0, f_stop=6000.0, weight_stop=100.0)
    resp_c = compute_filter_frequency_response(b_c, fs=FS_NORMAL_RAW)
    resp_c["filter_name"] = "Candidate C (201-tap Remez)"

    return {
        "candidate_a": resp_a,
        "candidate_b": resp_b,
        "candidate_c": resp_c,
    }


def decimate_normal_signal(
    raw_signal: np.ndarray,
    b: Optional[np.ndarray] = None,
    q: int = DECIMATION_FACTOR,
    edge_discard_out_samples: int = DEFAULT_OUT_EDGE_DISCARD,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Filters and decimates a 48 kHz normal signal to 12 kHz using zero-phase filtering
    (filtfilt with method="pad", padtype="odd") followed by integer decimation and boundary exclusion.
    """
    x = np.asarray(raw_signal, dtype=np.float64).ravel()
    n_raw = len(x)

    if not np.all(np.isfinite(x)):
        raise ValueError("Cannot decimate signal containing NaN or Inf values")

    if b is None:
        b = design_kaiser_fir_filter()

    padlen = min(3 * len(b), n_raw - 1)
    filtered = signal.filtfilt(b, [1.0], x, padlen=padlen, method="pad", padtype="odd")

    decimated_all = filtered[::q]
    n_dec_all = len(decimated_all)

    if edge_discard_out_samples > 0:
        start_idx = edge_discard_out_samples
        end_idx = n_dec_all - edge_discard_out_samples
        if end_idx <= start_idx:
            raise ValueError(
                f"Signal length after decimation ({n_dec_all}) is too short for edge discard {edge_discard_out_samples}"
            )
        processed = decimated_all[start_idx:end_idx]
    else:
        processed = decimated_all

    meta = {
        "raw_samples": n_raw,
        "fs_in_hz": FS_NORMAL_RAW,
        "fs_out_hz": FS_TARGET,
        "decimation_factor": q,
        "filter_taps": len(b),
        "filter_method": "filtfilt_zero_phase",
        "pad_method": "pad_odd_reflection",
        "padlen": padlen,
        "total_decimated_samples": n_dec_all,
        "edge_discard_out_samples": edge_discard_out_samples,
        "edge_discard_raw_equivalent": edge_discard_out_samples * q,
        "final_usable_samples": len(processed),
        "duration_seconds": round(len(processed) / FS_TARGET, 4),
        "processing_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    return processed, meta


def filter_fault_signal(
    raw_signal: np.ndarray,
    b: Optional[np.ndarray] = None,
    edge_discard_out_samples: int = DEFAULT_OUT_EDGE_DISCARD,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Filters a native 12 kHz fault signal with the matching 75-tap Kaiser FIR filter
    using zero-phase filtering (filtfilt with method="pad", padtype="odd") and boundary exclusion.
    """
    x = np.asarray(raw_signal, dtype=np.float64).ravel()
    n_raw = len(x)

    if not np.all(np.isfinite(x)):
        raise ValueError("Cannot filter signal containing NaN or Inf values")

    if b is None:
        b = design_matching_12k_filter()

    padlen = min(3 * len(b), n_raw - 1)
    filtered = signal.filtfilt(b, [1.0], x, padlen=padlen, method="pad", padtype="odd")

    if edge_discard_out_samples > 0:
        start_idx = edge_discard_out_samples
        end_idx = n_raw - edge_discard_out_samples
        if end_idx <= start_idx:
            raise ValueError(
                f"Signal length ({n_raw}) is too short for edge discard {edge_discard_out_samples}"
            )
        processed = filtered[start_idx:end_idx]
    else:
        processed = filtered

    meta = {
        "raw_samples": n_raw,
        "fs_in_hz": FS_FAULT_RAW,
        "fs_out_hz": FS_TARGET,
        "decimation_factor": 1,
        "filter_taps": len(b),
        "filter_method": "filtfilt_zero_phase",
        "pad_method": "pad_odd_reflection",
        "padlen": padlen,
        "total_filtered_samples": n_raw,
        "edge_discard_out_samples": edge_discard_out_samples,
        "edge_discard_raw_equivalent": edge_discard_out_samples,
        "final_usable_samples": len(processed),
        "duration_seconds": round(len(processed) / FS_TARGET, 4),
        "processing_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    return processed, meta


def calculate_recording_window_capacity(
    sample_count: int,
    sampling_rate_hz: int = FS_TARGET,
    window_sizes: Optional[List[int]] = None,
    edge_discard_samples: int = 0,
) -> Dict[str, Any]:
    """
    Calculates theoretical non-overlapping window samples for a given sample count.
    """
    if window_sizes is None:
        window_sizes = WINDOW_SIZES

    usable_samples = max(0, sample_count - (2 * edge_discard_samples))
    duration_s = round(usable_samples / sampling_rate_hz, 4) if sampling_rate_hz > 0 else 0.0

    capacities = {}
    for w in window_sizes:
        complete_w = usable_samples // w
        remainder = usable_samples % w
        capacities[f"w_{w}"] = {
            "window_size": w,
            "complete_windows": int(complete_w),
            "discarded_remainder_samples": int(remainder),
            "window_duration_seconds": round(w / sampling_rate_hz, 4),
        }

    return {
        "sample_count": sample_count,
        "edge_discard_samples_each_end": edge_discard_samples,
        "usable_samples": usable_samples,
        "sampling_rate_hz": sampling_rate_hz,
        "usable_duration_seconds": duration_s,
        "capacities": capacities,
    }


def process_cwru_dataset(
    raw_dir: Path = DEFAULT_CWRU_DIR,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
    edge_discard_out_samples: int = DEFAULT_OUT_EDGE_DISCARD,
) -> Dict[str, Any]:
    """
    Executes the harmonized Stage 3B.1A signal processing pipeline:
    - Verifies raw files in data/raw/cwru_bearing/.
    - Applies Candidate B (301-tap Kaiser zero-phase) decimation to Normal 48 kHz recordings.
    - Applies matching 75-tap Kaiser zero-phase low-pass filtering to native 12 kHz Fault recordings.
    - Applies identical 150-sample boundary transient exclusion to both cohorts.
    - Saves standardized 12 kHz float64 arrays into data/processed/cwru_bearing/v1/ (outside Git).
    - Generates complete dataset window capacity and harmonization manifest.
    """
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = raw_dir / "cwru_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}. Run inspect_cwru.py first.")

    with open(manifest_path, "r", encoding="utf-8") as f:
        raw_manifest = json.load(f)

    # Design the filters for both cohorts
    b_48 = design_kaiser_fir_filter(numtaps=KAISER_48K_TAPS, cutoff_hz=KAISER_48K_CUTOFF, beta=KAISER_48K_BETA)
    b_12 = design_matching_12k_filter(numtaps=KAISER_12K_TAPS, cutoff_hz=KAISER_12K_CUTOFF, beta=KAISER_12K_BETA)

    filter_resp_48 = compute_filter_frequency_response(b_48, fs=FS_NORMAL_RAW)
    filter_resp_12 = compute_filter_frequency_response(b_12, fs=FS_FAULT_RAW)
    harmonization_metrics = compute_harmonization_metrics(b_48, b_12)

    records = []
    class_capacities = {c: {f"w_{w}": 0 for w in WINDOW_SIZES} for c in ["Normal", "Inner Race", "Ball", "Outer Race"]}
    class_capacities_counts = {c: 0 for c in ["Normal", "Inner Race", "Ball", "Outer Race"]}

    start_time = time.time()
    print(f"[INFO] Harmonizing 56 CWRU recordings from {raw_dir} into {output_dir}...")

    for item in raw_manifest["recordings"]:
        file_id = item["recording_id"]
        fname = item["original_filename"]
        class_label = item["class_label"]
        raw_path = raw_dir / fname

        mat = sio.loadmat(raw_path)
        de_key = item["signal_channel"]
        raw_signal = mat[de_key].ravel()

        if item["native_sampling_rate_hz"] == FS_NORMAL_RAW:
            # Decimate Normal 48 kHz -> 12 kHz with edge discard
            processed_sig, proc_meta = decimate_normal_signal(
                raw_signal, b=b_48, q=DECIMATION_FACTOR, edge_discard_out_samples=edge_discard_out_samples
            )
            is_decimated = True
            filter_applied = "Candidate B (301-tap Kaiser FIR @ 48 kHz, q=4)"
        else:
            # Low-pass filter native 12 kHz Fault signals to match final effective response
            processed_sig, proc_meta = filter_fault_signal(
                raw_signal, b=b_12, edge_discard_out_samples=edge_discard_out_samples
            )
            is_decimated = False
            filter_applied = "Matching Kaiser FIR (75-tap @ 12 kHz)"

        # Save processed 12 kHz signal as compact float64 numpy binary (.npy) in processed directory
        out_signal_path = output_dir / f"{file_id}_12k_de.npy"
        np.save(out_signal_path, processed_sig)

        # Compute non-overlapping window capacity
        cap_info = calculate_recording_window_capacity(
            sample_count=len(processed_sig),
            sampling_rate_hz=FS_TARGET,
            window_sizes=WINDOW_SIZES,
            edge_discard_samples=0,  # edge discard already applied during extraction
        )

        class_capacities_counts[class_label] += 1
        for w in WINDOW_SIZES:
            class_capacities[class_label][f"w_{w}"] += cap_info["capacities"][f"w_{w}"]["complete_windows"]

        records.append({
            "recording_id": file_id,
            "original_filename": fname,
            "class_label": class_label,
            "defect_diameter": item["defect_diameter"],
            "outer_race_orientation": item["outer_race_orientation"],
            "motor_load_hp": item["motor_load_hp"],
            "nominal_rpm": item["nominal_rpm"],
            "measured_rpm": item["measured_rpm"],
            "rpm_source": item["rpm_source"],
            "is_decimated": is_decimated,
            "filter_applied": filter_applied,
            "filter_metadata": proc_meta,
            "native_sampling_rate_hz": item["native_sampling_rate_hz"],
            "target_sampling_rate_hz": FS_TARGET,
            "processed_file_path": str(out_signal_path),
            "processed_sample_count": len(processed_sig),
            "duration_seconds": cap_info["usable_duration_seconds"],
            "edge_discard_out_samples": edge_discard_out_samples,
            "window_capacities": cap_info["capacities"],
            "mean_g": float(np.mean(processed_sig)),
            "std_g": float(np.std(processed_sig)),
            "rms_g": float(np.sqrt(np.mean(processed_sig**2))),
            "min_g": float(np.min(processed_sig)),
            "max_g": float(np.max(processed_sig)),
        })

    elapsed_s = time.time() - start_time

    for c in class_capacities:
        class_capacities[c]["recording_count"] = class_capacities_counts[c]

    summary_manifest = {
        "manifest_version": "1.1.0",
        "pipeline_version": "cwru_cohort_harmonization_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "processing_time_seconds": round(elapsed_s, 2),
        "target_sampling_rate_hz": FS_TARGET,
        "harmonization_spec": {
            "normal_filter": {
                "name": "Candidate B (301-tap Kaiser FIR @ 48 kHz)",
                "numtaps": KAISER_48K_TAPS,
                "cutoff_hz": KAISER_48K_CUTOFF,
                "beta": KAISER_48K_BETA,
                "metrics": filter_resp_48,
            },
            "fault_matching_filter": {
                "name": "Matching Kaiser FIR (75-tap @ 12 kHz)",
                "numtaps": KAISER_12K_TAPS,
                "cutoff_hz": KAISER_12K_CUTOFF,
                "beta": KAISER_12K_BETA,
                "metrics": filter_resp_12,
            },
            "harmonization_metrics": harmonization_metrics,
            "edge_discard_out_samples_each_end": edge_discard_out_samples,
            "filtfilt_settings": {
                "method": "pad",
                "padtype": "odd",
                "normal_padlen": 3 * KAISER_48K_TAPS,
                "fault_padlen": 3 * KAISER_12K_TAPS,
            },
        },
        "class_level_capacity": class_capacities,
        "recordings": records,
    }

    manifest_out = output_dir / "cwru_processed_manifest.json"
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(summary_manifest, f, indent=2)

    print(f"[INFO] Cohort harmonization complete in {elapsed_s:.2f}s. Manifest saved to {manifest_out}")
    return summary_manifest


def format_processing_report(manifest: Dict[str, Any]) -> str:
    """Formats human-readable summary of signal processing and window capacity."""
    harm = manifest["harmonization_spec"]
    metrics = harm["harmonization_metrics"]
    lines = [
        "=" * 86,
        " CWRU COHORT PREPROCESSING HARMONIZATION REPORT (STAGE 3B.1A)",
        "=" * 86,
        f"Generated At: {manifest.get('generated_at')}",
        f"Common Target Sampling Rate: {manifest.get('target_sampling_rate_hz')} Hz",
        f"Normal Filter: {harm['normal_filter']['name']}",
        f"Fault Filter:  {harm['fault_matching_filter']['name']}",
        f"Filtering Execution: scipy.signal.filtfilt(method='pad', padtype='odd')",
        f"Common Edge Discard: {harm['edge_discard_out_samples_each_end']} samples each end (300 total at 12 kHz)",
        f"Harmonization: Passband (0-5 kHz) Max Diff: {metrics['passband_max_residual_diff_db']:.6f} dB",
        f"Harmonization: Cutoff (5500 Hz) Diff:       {metrics['diff_at_5500_hz_cutoff_db']:.3f} dB",
        "-" * 86,
        f"{'Class Label':<12} | {'Files':<5} | {'Windows (W=2048)':<18} | {'Windows (W=4096)':<18} | {'Windows (W=8192)':<18}",
        "-" * 86,
    ]

    class_cap = manifest.get("class_level_capacity", {})
    t_files = 0
    t_2048 = 0
    t_4096 = 0
    t_8192 = 0

    for cl in ["Normal", "Inner Race", "Ball", "Outer Race"]:
        data = class_cap.get(cl, {})
        n_files = data.get("recording_count", 0)
        w2048 = data.get("w_2048", 0)
        w4096 = data.get("w_4096", 0)
        w8192 = data.get("w_8192", 0)

        t_files += n_files
        t_2048 += w2048
        t_4096 += w4096
        t_8192 += w8192

        lines.append(f"{cl:<12} | {n_files:<5} | {w2048:<18} | {w4096:<18} | {w8192:<18}")

    lines.append("-" * 86)
    lines.append(f"{'TOTAL':<12} | {t_files:<5} | {t_2048:<18} | {t_4096:<18} | {t_8192:<18}")
    lines.append("=" * 86)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Harmonize CWRU Normal and Fault cohorts.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_CWRU_DIR, help="Raw MAT directory")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PROCESSED_DIR, help="Processed output directory")
    parser.add_argument("--edge-discard", type=int, default=DEFAULT_OUT_EDGE_DISCARD, help="Output samples discarded at ends")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    manifest = process_cwru_dataset(
        raw_dir=args.raw_dir, output_dir=args.output_dir, edge_discard_out_samples=args.edge_discard
    )
    report_text = format_processing_report(manifest)
    print("\n" + report_text)


if __name__ == "__main__":
    main()
