"""
Focused unit tests for CWRU dataset acquisition and MATLAB inspection utilities.
Validates structural inspection, channel identification, SHA-256 computation,
handling of corrupt or non-finite files, window capacity arithmetic, and manifest generation
using synthetic in-memory/temporary MATLAB fixtures.
"""

import json
from pathlib import Path
import tempfile
import numpy as np
import pytest
import scipy.io

from src.data.download_cwru import (
    CWRU_CATALOGUE,
    compute_sha256,
    download_recording,
    get_source_url,
)
from src.data.inspect_cwru import (
    WINDOW_SIZES,
    extract_rpm_variable,
    find_signal_channel,
    inspect_mat_file,
    inspect_all_cwru,
    generate_window_capacity_report,
)


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def test_cwru_catalogue_structure():
    """Verify catalogue contains exactly 56 unique, valid recordings matching the 4 classes."""
    assert len(CWRU_CATALOGUE) == 56

    file_ids = [item["file_id"] for item in CWRU_CATALOGUE]
    assert len(set(file_ids)) == 56, "Catalogue contains duplicate file_ids"

    classes = [item["class_label"] for item in CWRU_CATALOGUE]
    class_counts = {c: classes.count(c) for c in set(classes)}

    assert class_counts["Normal"] == 4
    assert class_counts["Inner Race"] == 12
    assert class_counts["Ball"] == 12
    assert class_counts["Outer Race"] == 28

    # Verify normal baseline sampling rates are 48 kHz and fault recordings are 12 kHz
    for item in CWRU_CATALOGUE:
        if item["class_label"] == "Normal":
            assert item["native_sampling_rate_hz"] == 48000
        else:
            assert item["native_sampling_rate_hz"] == 12000
        assert item["motor_load_hp"] in (0, 1, 2, 3)
        assert item["nominal_rpm"] in (1797, 1772, 1750, 1730)


def test_compute_sha256(temp_dir):
    """Verify SHA-256 calculation matches known cryptographic digest."""
    test_file = temp_dir / "test_blob.bin"
    test_data = b"Predictive Maintenance Intelligence Benchmark 2026"
    test_file.write_bytes(test_data)

    digest = compute_sha256(test_file)
    import hashlib
    expected_digest = hashlib.sha256(test_data).hexdigest()
    assert digest == expected_digest


def test_find_signal_channel():
    """Verify channel key resolution handles valid, missing, and ambiguous cases."""
    # 1. Single valid DE channel
    dict_valid = {
        "__header__": b"MATLAB 5.0",
        "X105_DE_time": np.zeros((1000, 1)),
        "X105_FE_time": np.zeros((1000, 1)),
        "X105RPM": np.array([[1750]]),
    }
    key, candidates, disambiguated = find_signal_channel(dict_valid, "DE_time")
    assert key == "X105_DE_time"
    assert candidates == ["X105_DE_time"]
    assert disambiguated is False

    # 2. Missing DE channel
    dict_missing = {
        "__header__": b"MATLAB 5.0",
        "X105_FE_time": np.zeros((1000, 1)),
    }
    key, candidates, disambiguated = find_signal_channel(dict_missing, "DE_time")
    assert key is None
    assert candidates == []
    assert disambiguated is False

    # 3. Ambiguous multiple DE channels without file_id
    dict_ambiguous = {
        "X098_DE_time": np.zeros((1000, 1)),
        "X099_DE_time": np.zeros((1000, 1)),
    }
    key, candidates, disambiguated = find_signal_channel(dict_ambiguous, "DE_time")
    assert key is None
    assert len(candidates) == 2
    assert disambiguated is False

    # 4. Ambiguous multiple DE channels resolved via file_id matching
    key, candidates, disambiguated = find_signal_channel(dict_ambiguous, "DE_time", file_id="99")
    assert key == "X099_DE_time"
    assert len(candidates) == 2
    assert disambiguated is True


def test_extract_rpm_variable():
    """Verify RPM extraction extracts valid scalars within reasonable motor speed bounds."""
    # Valid scalar RPM array
    dict_valid_rpm = {"X105RPM": np.array([[1772]])}
    rpm_val, var_name = extract_rpm_variable(dict_valid_rpm)
    assert rpm_val == 1772.0
    assert var_name == "X105RPM"

    # Missing RPM
    dict_no_rpm = {"X105_DE_time": np.zeros(500)}
    rpm_val, var_name = extract_rpm_variable(dict_no_rpm)
    assert rpm_val is None
    assert var_name is None

    # Unphysical / out of bound RPM (e.g. 0 or 100,000)
    dict_invalid_rpm = {"RPM": np.array([[50000]])}
    rpm_val, var_name = extract_rpm_variable(dict_invalid_rpm)
    assert rpm_val is None


def test_inspect_valid_synthetic_mat_file(temp_dir):
    """Verify complete inspection of a valid synthetic .mat file."""
    mat_path = temp_dir / "105.mat"
    num_samples = 12288  # exactly 3 windows of 4096, 6 of 2048, 1 of 8192
    rng = np.random.default_rng(42)
    fake_signal = rng.standard_normal((num_samples, 1)).astype(np.float64)

    scipy.io.savemat(
        mat_path,
        {
            "X105_DE_time": fake_signal,
            "X105_FE_time": rng.standard_normal((num_samples, 1)),
            "X105RPM": np.array([[1797]]),
        },
    )

    catalogue_entry = {
        "file_id": "105",
        "filename": "105.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    }

    result = inspect_mat_file(mat_path, catalogue_entry=catalogue_entry)

    assert result["inspection_status"] == "VALID"
    assert result["recording_id"] == "105"
    assert result["class_label"] == "Inner Race"
    assert result["signal_channel"] == "X105_DE_time"
    assert result["fe_channel"] == "X105_FE_time"
    assert result["sample_count"] == num_samples
    assert result["duration_seconds"] == round(12288 / 12000, 4)
    assert result["measured_rpm"] == 1797.0
    assert result["is_finite"] is True
    assert result["sha256"] is not None

    # Check window capacity arithmetic
    caps = result["window_capacities"]
    assert caps["w_2048"]["complete_windows"] == 6
    assert caps["w_2048"]["discarded_remainder"] == 0
    assert caps["w_4096"]["complete_windows"] == 3
    assert caps["w_4096"]["discarded_remainder"] == 0
    assert caps["w_8192"]["complete_windows"] == 1
    assert caps["w_8192"]["discarded_remainder"] == 12288 - 8192


def test_inspect_corrupted_mat_file(temp_dir):
    """Verify corrupted / truncated MATLAB files are safely reported."""
    corrupt_path = temp_dir / "999.mat"
    corrupt_path.write_bytes(b"MATLAB 5.0 broken header without content")

    result = inspect_mat_file(corrupt_path)
    assert result["inspection_status"] == "CORRUPTED_MAT_FILE"
    assert "error" in result
    assert result["file_size_bytes"] > 0


def test_inspect_empty_file(temp_dir):
    """Verify 0-byte file handling."""
    empty_path = temp_dir / "empty.mat"
    empty_path.touch()

    result = inspect_mat_file(empty_path)
    assert result["inspection_status"] == "EMPTY_FILE"
    assert result["file_size_bytes"] == 0


def test_inspect_missing_file(temp_dir):
    """Verify non-existent file handling."""
    missing_path = temp_dir / "does_not_exist.mat"
    result = inspect_mat_file(missing_path)
    assert result["inspection_status"] == "FILE_NOT_FOUND"


def test_inspect_non_finite_values(temp_dir):
    """Verify detection of NaN and Inf in signal arrays."""
    nan_path = temp_dir / "nan_signal.mat"
    signal = np.array([0.1, 0.2, np.nan, 0.4, np.inf, -np.inf, 0.5])
    scipy.io.savemat(nan_path, {"X100_DE_time": signal})

    result = inspect_mat_file(nan_path)
    assert result["inspection_status"] == "NON_FINITE_DATA"
    assert result["nan_count"] == 1
    assert result["inf_count"] == 2


def test_inspect_missing_channel(temp_dir):
    """Verify missing drive-end signal is reported."""
    no_de_path = temp_dir / "no_de.mat"
    scipy.io.savemat(no_de_path, {"some_other_var": np.ones((500, 1))})

    result = inspect_mat_file(no_de_path)
    assert result["inspection_status"] == "MISSING_DE_CHANNEL"


def test_manifest_and_report_generation(temp_dir):
    """Verify manifest dictionary aggregation and capacity reporting."""
    # Create two synthetic files corresponding to catalogue items 97 and 105
    file_97 = temp_dir / "97.mat"
    file_105 = temp_dir / "105.mat"

    scipy.io.savemat(file_97, {"X097_DE_time": np.zeros((48000, 1)), "RPM": np.array([[1797]])})
    scipy.io.savemat(file_105, {"X105_DE_time": np.zeros((12000, 1)), "X105RPM": np.array([[1797]])})

    manifest = inspect_all_cwru(data_dir=temp_dir)
    assert manifest["manifest_version"] == "1.0.0"
    assert manifest["valid_recordings_found"] == 2
    assert manifest["missing_recordings"] == 54

    report_str = generate_window_capacity_report(manifest)
    assert "CWRU BEARING DATASET — THEORETICAL WINDOW CAPACITY REPORT" in report_str
    assert "Normal" in report_str
    assert "Inner Race" in report_str

    # Verify JSON serialization works without error
    serialized = json.dumps(manifest)
    deserialized = json.loads(serialized)
    assert deserialized["valid_recordings_found"] == 2
