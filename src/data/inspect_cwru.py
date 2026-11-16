"""
CWRU Bearing Data Center MATLAB source-file inspection and manifest generator.
Parses downloaded .mat files, validates structure and integrity, extracts sensor arrays,
and calculates theoretical window capacity across 2048, 4096, and 8192 sample regimes.

LEGAL & SCIENTIFIC BOUNDARY:
This utility performs strictly local, read-only inspection of benchmark research recordings.
It does not apply decimation, filtering, or feature extraction.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import scipy.io

# Ensure project root is accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR
from src.data.download_cwru import CWRU_CATALOGUE, DEFAULT_CWRU_DIR, compute_sha256, get_source_url

logger = logging.getLogger(__name__)

# Standard window lengths evaluated for spectral and mechanical trade-offs
WINDOW_SIZES = [2048, 4096, 8192]


def find_signal_channel(
    mat_dict: Dict[str, Any], channel_suffix: str = "DE_time", file_id: Optional[str] = None
) -> Tuple[Optional[str], List[str], bool]:
    """
    Identifies candidate signal arrays matching a given channel suffix (e.g. DE_time).

    Returns
    -------
    Tuple[Optional[str], List[str], bool]
        (selected_key, all_matching_keys, was_disambiguated)
        If exactly one key matches, selected_key is that key.
        If multiple keys match and file_id matches exactly one, it is selected with was_disambiguated=True.
        If zero or multiple remain ambiguous, selected_key is None to prevent silent error.
    """
    candidates = []
    for k, v in mat_dict.items():
        if k.startswith("__"):
            continue
        # Check if key ends with or contains the channel suffix (case-insensitive)
        if channel_suffix.lower() in k.lower():
            if isinstance(v, np.ndarray) and v.size > 0:
                candidates.append(k)

    if len(candidates) == 1:
        return candidates[0], candidates, False

    if len(candidates) > 1 and file_id:
        id_str = str(file_id).strip()
        id_padded = f"{int(id_str):03d}" if id_str.isdigit() else id_str
        matched = [
            c for c in candidates
            if f"X{id_padded}_" in c or f"X{id_str}_" in c or c.startswith(f"X{id_padded}") or c.startswith(f"X{id_str}")
        ]
        if len(matched) == 1:
            return matched[0], candidates, True

    return None, candidates, False


def extract_rpm_variable(mat_dict: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
    """
    Searches for an RPM scalar or array in the MATLAB dictionary.

    Returns
    -------
    Tuple[Optional[float], Optional[str]]
        (rpm_value, variable_name)
    """
    for k, v in mat_dict.items():
        if k.startswith("__"):
            continue
        if "rpm" in k.lower():
            try:
                arr = np.asarray(v).ravel()
                if len(arr) > 0 and np.isfinite(arr[0]):
                    val = float(arr[0])
                    if 500.0 <= val <= 5000.0:
                        return val, k
            except Exception:
                continue
    return None, None


def inspect_mat_file(file_path: Path, catalogue_entry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Inspects a single CWRU .mat file.

    Parameters
    ----------
    file_path : Path
        Path to the local .mat file.
    catalogue_entry : Optional[Dict[str, Any]]
        Known catalogue entry if available.

    Returns
    -------
    Dict[str, Any]
        Structured inspection result containing metadata, channel info, statistics, and validation status.
    """
    file_path = Path(file_path)
    file_id = file_path.stem
    filename = file_path.name

    if not file_path.exists():
        return {
            "recording_id": file_id,
            "original_filename": filename,
            "inspection_status": "FILE_NOT_FOUND",
            "error": f"File does not exist: {file_path}",
        }

    file_size_bytes = file_path.stat().st_size
    if file_size_bytes == 0:
        return {
            "recording_id": file_id,
            "original_filename": filename,
            "inspection_status": "EMPTY_FILE",
            "file_size_bytes": 0,
            "error": "File has 0 bytes",
        }

    sha256 = compute_sha256(file_path)

    try:
        mat_dict = scipy.io.loadmat(file_path)
    except Exception as exc:
        return {
            "recording_id": file_id,
            "original_filename": filename,
            "inspection_status": "CORRUPTED_MAT_FILE",
            "file_size_bytes": file_size_bytes,
            "sha256": sha256,
            "error": f"Failed to parse MATLAB file: {str(exc)}",
        }

    # Discover variables (excluding internal MATLAB keys)
    var_names = [k for k in mat_dict.keys() if not k.startswith("__")]

    warnings: List[str] = []

    # Locate Drive-End (DE) signal
    de_key, de_candidates, de_disambiguated = find_signal_channel(mat_dict, "DE_time", file_id=file_id)
    fe_key, fe_candidates, _ = find_signal_channel(mat_dict, "FE_time", file_id=file_id)
    ba_key, ba_candidates, _ = find_signal_channel(mat_dict, "BA_time", file_id=file_id)

    if de_disambiguated:
        warnings.append(
            f"Disambiguated DE signal channel to '{de_key}' from multiple candidates {de_candidates} using recording ID '{file_id}'."
        )

    if not de_key:
        status = "AMBIGUOUS_DE_CHANNEL" if len(de_candidates) > 1 else "MISSING_DE_CHANNEL"
        return {
            "recording_id": file_id,
            "original_filename": filename,
            "inspection_status": status,
            "file_size_bytes": file_size_bytes,
            "sha256": sha256,
            "available_variables": var_names,
            "de_candidates": de_candidates,
            "warnings": warnings,
            "error": f"Drive-End signal channel resolution failed ({status})",
        }

    # Extract signal array and compute physical stats
    raw_signal = np.asarray(mat_dict[de_key]).ravel()
    sample_count = int(raw_signal.size)
    data_shape = list(mat_dict[de_key].shape)

    is_all_finite = bool(np.all(np.isfinite(raw_signal)))
    nan_count = int(np.isnan(raw_signal).sum())
    inf_count = int(np.isinf(raw_signal).sum())

    if not is_all_finite:
        return {
            "recording_id": file_id,
            "original_filename": filename,
            "inspection_status": "NON_FINITE_DATA",
            "signal_channel": de_key,
            "sample_count": sample_count,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "sha256": sha256,
            "warnings": warnings,
            "error": f"Signal contains non-finite values (NaN: {nan_count}, Inf: {inf_count})",
        }

    sig_min = float(np.min(raw_signal))
    sig_max = float(np.max(raw_signal))
    sig_mean = float(np.mean(raw_signal))
    sig_std = float(np.std(raw_signal))

    # Resolve catalogue metadata
    class_label = catalogue_entry["class_label"] if catalogue_entry else "Unknown"
    defect_diameter = catalogue_entry["defect_diameter"] if catalogue_entry else "Unknown"
    outer_race_orientation = catalogue_entry["outer_race_orientation"] if catalogue_entry else "Unknown"
    motor_load_hp = catalogue_entry["motor_load_hp"] if catalogue_entry else None
    nominal_rpm = catalogue_entry["nominal_rpm"] if catalogue_entry else None
    native_sampling_rate_hz = catalogue_entry["native_sampling_rate_hz"] if catalogue_entry else None

    # Extract measured RPM if stored in MATLAB file
    measured_rpm, rpm_var_name = extract_rpm_variable(mat_dict)
    rpm_source = "MATLAB_VARIABLE" if measured_rpm is not None else "NOMINAL_CATALOGUE"
    if measured_rpm is None:
        warnings.append(
            f"No RPM variable found in MATLAB workspace. Inferred nominal RPM from catalogue ({nominal_rpm if catalogue_entry else 'unknown'})."
        )

    # Calculate recording duration
    duration_seconds = None
    if native_sampling_rate_hz and native_sampling_rate_hz > 0:
        duration_seconds = round(sample_count / native_sampling_rate_hz, 4)

    # Compute window capacity across standard window lengths
    window_capacities: Dict[str, Dict[str, int]] = {}
    for w in WINDOW_SIZES:
        complete_windows = sample_count // w
        discarded_remainder = sample_count % w
        window_capacities[f"w_{w}"] = {
            "complete_windows": complete_windows,
            "discarded_remainder": discarded_remainder,
        }

    return {
        # Source-provided & provenance metadata
        "recording_id": file_id,
        "original_filename": filename,
        "file_size_bytes": file_size_bytes,
        "sha256": sha256,
        "source_url": get_source_url(file_id),
        "source_page": catalogue_entry.get("catalogue_page") if catalogue_entry else None,
        "inspection_timestamp": datetime.now(timezone.utc).isoformat(),
        # Verified catalogue metadata
        "class_label": class_label,
        "defect_diameter": defect_diameter,
        "outer_race_orientation": outer_race_orientation,
        "motor_load_hp": motor_load_hp,
        "nominal_rpm": nominal_rpm,
        "native_sampling_rate_hz": native_sampling_rate_hz,
        # Inferred / extracted signal details
        "signal_channel": de_key,
        "fe_channel": fe_key,
        "ba_channel": ba_key,
        "data_shape": data_shape,
        "sample_count": sample_count,
        "duration_seconds": duration_seconds,
        "measured_rpm": measured_rpm,
        "rpm_source": rpm_source,
        "rpm_variable_name": rpm_var_name,
        "warnings": warnings,
        # Numerical integrity metrics
        "is_finite": is_all_finite,
        "min_amplitude_g": sig_min,
        "max_amplitude_g": sig_max,
        "mean_amplitude_g": sig_mean,
        "std_amplitude_g": sig_std,
        # Window capacities
        "window_capacities": window_capacities,
        "inspection_status": "VALID",
    }


def inspect_all_cwru(data_dir: Path = DEFAULT_CWRU_DIR) -> Dict[str, Any]:
    """
    Inspects all 56 recordings in the CWRU catalogue from the given data directory.

    Returns
    -------
    Dict[str, Any]
        Complete manifest containing summary, recording records, and window capacity breakdown.
    """
    data_dir = Path(data_dir)
    cat_by_id = {item["file_id"]: item for item in CWRU_CATALOGUE}

    records: List[Dict[str, Any]] = []
    valid_count = 0
    missing_count = 0
    error_count = 0

    print(f"[INFO] Inspecting CWRU dataset files in {data_dir}...")
    for item in CWRU_CATALOGUE:
        file_id = item["file_id"]
        filename = item["filename"]
        file_path = data_dir / filename

        rec = inspect_mat_file(file_path, catalogue_entry=item)
        records.append(rec)

        status = rec.get("inspection_status")
        if status == "VALID":
            valid_count += 1
        elif status == "FILE_NOT_FOUND":
            missing_count += 1
        else:
            error_count += 1

    # Class-level window capacity aggregation
    class_capacities: Dict[str, Dict[str, int]] = {}
    for rec in records:
        if rec.get("inspection_status") != "VALID":
            continue
        c_label = rec["class_label"]
        if c_label not in class_capacities:
            class_capacities[c_label] = {f"w_{w}": 0 for w in WINDOW_SIZES}
            class_capacities[c_label]["recording_count"] = 0
            class_capacities[c_label]["total_samples"] = 0

        class_capacities[c_label]["recording_count"] += 1
        class_capacities[c_label]["total_samples"] += rec["sample_count"]
        for w in WINDOW_SIZES:
            class_capacities[c_label][f"w_{w}"] += rec["window_capacities"][f"w_{w}"]["complete_windows"]

    manifest = {
        "manifest_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "total_recordings_specified": len(CWRU_CATALOGUE),
        "valid_recordings_found": valid_count,
        "missing_recordings": missing_count,
        "corrupted_or_invalid_recordings": error_count,
        "class_level_capacity": class_capacities,
        "recordings": records,
    }

    return manifest


def generate_window_capacity_report(manifest: Dict[str, Any]) -> str:
    """
    Formats a detailed human-readable window capacity report table.
    """
    lines = [
        "=" * 80,
        " CWRU BEARING DATASET — THEORETICAL WINDOW CAPACITY REPORT",
        "=" * 80,
        f"Generated At: {manifest.get('generated_at')}",
        f"Data Directory: {manifest.get('data_dir')}",
        f"Recordings Validated: {manifest.get('valid_recordings_found')} / {manifest.get('total_recordings_specified')}",
        "-" * 80,
        f"{'Class Label':<12} | {'Files':<5} | {'Total Samples':<14} | {'W=2048':<8} | {'W=4096':<8} | {'W=8192':<8}",
        "-" * 80,
    ]

    class_cap = manifest.get("class_level_capacity", {})
    total_files = 0
    total_samples = 0
    total_w2048 = 0
    total_w4096 = 0
    total_w8192 = 0

    for c_label in ["Normal", "Inner Race", "Ball", "Outer Race"]:
        data = class_cap.get(c_label, {})
        n_files = data.get("recording_count", 0)
        n_samples = data.get("total_samples", 0)
        w2048 = data.get("w_2048", 0)
        w4096 = data.get("w_4096", 0)
        w8192 = data.get("w_8192", 0)

        total_files += n_files
        total_samples += n_samples
        total_w2048 += w2048
        total_w4096 += w4096
        total_w8192 += w8192

        lines.append(
            f"{c_label:<12} | {n_files:<5} | {n_samples:<14,d} | {w2048:<8} | {w4096:<8} | {w8192:<8}"
        )

    lines.append("-" * 80)
    lines.append(
        f"{'TOTAL':<12} | {total_files:<5} | {total_samples:<14,d} | {total_w2048:<8} | {total_w4096:<8} | {total_w8192:<8}"
    )
    lines.append("=" * 80)
    lines.append("INDIVIDUAL RECORDING BREAKDOWN (First 10 recordings preview):")
    lines.append(
        f"{'ID':<6} | {'Class':<11} | {'Load':<4} | {'Rate':<6} | {'Samples':<8} | {'Dur (s)':<7} | {'W=2048':<6} | {'W=4096':<6} | {'W=8192':<6} | {'Rem 4k':<6}"
    )
    lines.append("-" * 80)

    for rec in manifest.get("recordings", [])[:15]:
        if rec.get("inspection_status") != "VALID":
            lines.append(f"{rec.get('recording_id'):<6} | {rec.get('inspection_status'):<40}")
            continue

        rid = rec["recording_id"]
        cl = rec["class_label"][:11]
        load = rec["motor_load_hp"]
        rate = f"{rec['native_sampling_rate_hz']//1000}k"
        samples = rec["sample_count"]
        dur = f"{rec['duration_seconds']:.2f}" if rec.get("duration_seconds") else "--"
        w2048 = rec["window_capacities"]["w_2048"]["complete_windows"]
        w4096 = rec["window_capacities"]["w_4096"]["complete_windows"]
        w8192 = rec["window_capacities"]["w_8192"]["complete_windows"]
        rem4k = rec["window_capacities"]["w_4096"]["discarded_remainder"]

        lines.append(
            f"{rid:<6} | {cl:<11} | {load:<4} | {rate:<6} | {samples:<8} | {dur:<7} | {w2048:<6} | {w4096:<6} | {w8192:<6} | {rem4k:<6}"
        )

    if len(manifest.get("recordings", [])) > 15:
        lines.append(f"... ({len(manifest['recordings']) - 15} additional recordings documented in manifest.json)")

    lines.append("=" * 80)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect CWRU Bearing Data Center MAT recordings.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CWRU_DIR, help="Directory containing .mat files")
    parser.add_argument("--manifest-out", type=Path, default=None, help="Optional output path for manifest JSON")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional output path for text capacity report")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    manifest = inspect_all_cwru(data_dir=args.data_dir)

    report_str = generate_window_capacity_report(manifest)
    print("\n" + report_str)

    manifest_path = args.manifest_out or (args.data_dir / "cwru_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[INFO] Manifest JSON saved to {manifest_path}")

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_out, "w", encoding="utf-8") as f:
            f.write(report_str)
        print(f"[INFO] Report text saved to {args.report_out}")


if __name__ == "__main__":
    main()
