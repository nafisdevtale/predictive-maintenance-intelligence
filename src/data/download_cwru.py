"""
CWRU Bearing Data Center acquisition module.
Downloads the approved 56-recording benchmark collection from Case Western Reserve University.

LEGAL & LICENSING BOUNDARY:
This dataset is downloaded for local research and benchmark evaluation only.
Downloaded files must remain outside version control and must not be redistributed
commercially without explicit rights clearance from Case Western Reserve University.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

# Ensure project root is accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR

logger = logging.getLogger(__name__)

# Default storage location (strictly ignored by .gitignore)
DEFAULT_CWRU_DIR = DATA_DIR / "raw" / "cwru_bearing"
BASE_URL = "https://engineering.case.edu/sites/default/files"

# Official 56-recording benchmark catalogue
# 4 Normal (48 kHz) + 12 Inner Race (12 kHz) + 12 Ball (12 kHz) + 28 Outer Race (12 kHz)
CWRU_CATALOGUE: List[Dict[str, Any]] = [
    # --- Normal Baseline Data (Native 48 kHz) ---
    {
        "file_id": "97",
        "filename": "97.mat",
        "class_label": "Normal",
        "defect_diameter": "None",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 48000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/normal-baseline-data",
    },
    {
        "file_id": "98",
        "filename": "98.mat",
        "class_label": "Normal",
        "defect_diameter": "None",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 48000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/normal-baseline-data",
    },
    {
        "file_id": "99",
        "filename": "99.mat",
        "class_label": "Normal",
        "defect_diameter": "None",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 48000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/normal-baseline-data",
    },
    {
        "file_id": "100",
        "filename": "100.mat",
        "class_label": "Normal",
        "defect_diameter": "None",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 48000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/normal-baseline-data",
    },
    # --- 12k Drive End Bearing Fault Data: Inner Race (0.007") ---
    {
        "file_id": "105",
        "filename": "105.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "106",
        "filename": "106.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "107",
        "filename": "107.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "108",
        "filename": "108.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Inner Race (0.014") ---
    {
        "file_id": "169",
        "filename": "169.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.014",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "170",
        "filename": "170.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.014",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "171",
        "filename": "171.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.014",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "172",
        "filename": "172.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.014",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Inner Race (0.021") ---
    {
        "file_id": "209",
        "filename": "209.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "210",
        "filename": "210.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "211",
        "filename": "211.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "212",
        "filename": "212.mat",
        "class_label": "Inner Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Ball (0.007") ---
    {
        "file_id": "118",
        "filename": "118.mat",
        "class_label": "Ball",
        "defect_diameter": "0.007",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "119",
        "filename": "119.mat",
        "class_label": "Ball",
        "defect_diameter": "0.007",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "120",
        "filename": "120.mat",
        "class_label": "Ball",
        "defect_diameter": "0.007",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "121",
        "filename": "121.mat",
        "class_label": "Ball",
        "defect_diameter": "0.007",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Ball (0.014") ---
    {
        "file_id": "185",
        "filename": "185.mat",
        "class_label": "Ball",
        "defect_diameter": "0.014",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "186",
        "filename": "186.mat",
        "class_label": "Ball",
        "defect_diameter": "0.014",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "187",
        "filename": "187.mat",
        "class_label": "Ball",
        "defect_diameter": "0.014",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "188",
        "filename": "188.mat",
        "class_label": "Ball",
        "defect_diameter": "0.014",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Ball (0.021") ---
    {
        "file_id": "222",
        "filename": "222.mat",
        "class_label": "Ball",
        "defect_diameter": "0.021",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "223",
        "filename": "223.mat",
        "class_label": "Ball",
        "defect_diameter": "0.021",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "224",
        "filename": "224.mat",
        "class_label": "Ball",
        "defect_diameter": "0.021",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "225",
        "filename": "225.mat",
        "class_label": "Ball",
        "defect_diameter": "0.021",
        "outer_race_orientation": "N/A",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Outer Race (0.007" Centered @ 6:00) ---
    {
        "file_id": "130",
        "filename": "130.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "131",
        "filename": "131.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "132",
        "filename": "132.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "133",
        "filename": "133.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Outer Race (0.007" Orthogonal @ 3:00) ---
    {
        "file_id": "144",
        "filename": "144.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Orthogonal @ 3:00",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "145",
        "filename": "145.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Orthogonal @ 3:00",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "146",
        "filename": "146.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Orthogonal @ 3:00",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "147",
        "filename": "147.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Orthogonal @ 3:00",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Outer Race (0.007" Opposite @ 12:00) ---
    {
        "file_id": "156",
        "filename": "156.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Opposite @ 12:00",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "158",
        "filename": "158.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Opposite @ 12:00",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "159",
        "filename": "159.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Opposite @ 12:00",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "160",
        "filename": "160.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.007",
        "outer_race_orientation": "Opposite @ 12:00",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Outer Race (0.014" Centered @ 6:00) ---
    {
        "file_id": "197",
        "filename": "197.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.014",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "198",
        "filename": "198.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.014",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "199",
        "filename": "199.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.014",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "200",
        "filename": "200.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.014",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Outer Race (0.021" Centered @ 6:00) ---
    {
        "file_id": "234",
        "filename": "234.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "235",
        "filename": "235.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "236",
        "filename": "236.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "237",
        "filename": "237.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Centered @ 6:00",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Outer Race (0.021" Orthogonal @ 3:00) ---
    {
        "file_id": "246",
        "filename": "246.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Orthogonal @ 3:00",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "247",
        "filename": "247.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Orthogonal @ 3:00",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "248",
        "filename": "248.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Orthogonal @ 3:00",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "249",
        "filename": "249.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Orthogonal @ 3:00",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    # --- 12k Drive End Bearing Fault Data: Outer Race (0.021" Opposite @ 12:00) ---
    {
        "file_id": "258",
        "filename": "258.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Opposite @ 12:00",
        "motor_load_hp": 0,
        "nominal_rpm": 1797,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "259",
        "filename": "259.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Opposite @ 12:00",
        "motor_load_hp": 1,
        "nominal_rpm": 1772,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "260",
        "filename": "260.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Opposite @ 12:00",
        "motor_load_hp": 2,
        "nominal_rpm": 1750,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
    {
        "file_id": "261",
        "filename": "261.mat",
        "class_label": "Outer Race",
        "defect_diameter": "0.021",
        "outer_race_orientation": "Opposite @ 12:00",
        "motor_load_hp": 3,
        "nominal_rpm": 1730,
        "native_sampling_rate_hz": 12000,
        "catalogue_page": "https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data",
    },
]


def compute_sha256(file_path: Path) -> str:
    """Computes SHA-256 hash of a local file in 64 KB chunks."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_source_url(file_id: str) -> str:
    """Constructs official download URL for a CWRU recording."""
    return f"{BASE_URL}/{file_id}.mat"


def download_recording(
    item: Dict[str, Any],
    dest_dir: Path,
    timeout_seconds: int = 30,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Downloads a single CWRU MAT file from the official portal with validation.

    Parameters
    ----------
    item : Dict[str, Any]
        Catalogue entry dictionary.
    dest_dir : Path
        Directory to store the downloaded .mat file.
    timeout_seconds : int
        HTTP socket timeout.
    force : bool
        If True, re-downloads even if valid file exists.

    Returns
    -------
    Dict[str, Any]
        Download result record containing status, file path, size, and sha256.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    file_id = item["file_id"]
    filename = item.get("filename", f"{file_id}.mat")
    target_path = dest_dir / filename
    temp_path = dest_dir / f"{filename}.part"
    source_url = get_source_url(file_id)

    # Check if already downloaded and valid
    if target_path.exists() and not force:
        file_size = target_path.stat().st_size
        if file_size > 0:
            file_sha256 = compute_sha256(target_path)
            logger.info("Found existing valid file for %s (%d bytes)", filename, file_size)
            return {
                "file_id": file_id,
                "filename": filename,
                "target_path": str(target_path),
                "source_url": source_url,
                "status": "EXISTS",
                "bytes_downloaded": file_size,
                "sha256": file_sha256,
                "download_timestamp": datetime.fromtimestamp(
                    target_path.stat().st_mtime, tz=timezone.utc
                ).isoformat(),
            }

    # Perform download
    logger.info("Downloading %s from %s ...", filename, source_url)
    req = urllib.request.Request(
        source_url,
        headers={"User-Agent": "Predictive-Maintenance-Intelligence-CWRU-Downloader/1.0"},
    )

    start_time = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
            http_status = response.status
            if http_status != 200:
                raise urllib.error.HTTPError(
                    source_url, http_status, f"Unexpected HTTP status {http_status}", response.headers, None
                )

            content_length = response.headers.get("Content-Length")
            expected_bytes = int(content_length) if content_length and content_length.isdigit() else None

            # Stream download to temporary file
            with open(temp_path, "wb") as f_out:
                bytes_read = 0
                while chunk := response.read(65536):
                    f_out.write(chunk)
                    bytes_read += len(chunk)

            # Validate byte count if content length header was provided
            if expected_bytes is not None and bytes_read != expected_bytes:
                if temp_path.exists():
                    temp_path.unlink()
                raise IOError(
                    f"Incomplete download for {filename}: expected {expected_bytes} bytes, got {bytes_read}"
                )

            if bytes_read == 0:
                if temp_path.exists():
                    temp_path.unlink()
                raise IOError(f"Empty download for {filename} (0 bytes received)")

            # Atomic rename from .part to target
            temp_path.replace(target_path)
            file_sha256 = compute_sha256(target_path)
            download_timestamp = datetime.now(timezone.utc).isoformat()
            duration_s = time.time() - start_time

            logger.info(
                "Successfully downloaded %s (%d bytes, %.2fs, sha256=%s)",
                filename,
                bytes_read,
                duration_s,
                file_sha256[:12],
            )

            return {
                "file_id": file_id,
                "filename": filename,
                "target_path": str(target_path),
                "source_url": source_url,
                "status": "DOWNLOADED",
                "bytes_downloaded": bytes_read,
                "sha256": file_sha256,
                "download_timestamp": download_timestamp,
            }

    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink()
        logger.error("Download failed for %s (%s): %s", filename, source_url, str(exc))
        return {
            "file_id": file_id,
            "filename": filename,
            "target_path": str(target_path),
            "source_url": source_url,
            "status": "FAILED",
            "error": str(exc),
            "sha256": None,
            "download_timestamp": datetime.now(timezone.utc).isoformat(),
        }


def download_all_cwru(
    dest_dir: Path = DEFAULT_CWRU_DIR,
    file_ids: Optional[List[str]] = None,
    force: bool = False,
    timeout_seconds: int = 30,
) -> Dict[str, Any]:
    """
    Downloads all 56 recordings from the CWRU benchmark catalogue.

    Returns summary manifest dictionary.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    items_to_download = CWRU_CATALOGUE
    if file_ids:
        selected_ids = set(str(fid).strip() for fid in file_ids)
        items_to_download = [item for item in CWRU_CATALOGUE if item["file_id"] in selected_ids]

    results = []
    success_count = 0
    fail_count = 0
    exists_count = 0

    print(f"[INFO] Initiating acquisition of {len(items_to_download)} CWRU recordings into {dest_dir}...")
    for idx, item in enumerate(items_to_download, 1):
        print(f"[{idx:02d}/{len(items_to_download):02d}] Processing {item['filename']} ({item['class_label']})...", end=" ")
        res = download_recording(item, dest_dir=dest_dir, timeout_seconds=timeout_seconds, force=force)
        results.append(res)
        status = res["status"]
        if status == "DOWNLOADED":
            success_count += 1
            print(f"DONE ({res['bytes_downloaded']} bytes)")
        elif status == "EXISTS":
            exists_count += 1
            print(f"EXISTS ({res['bytes_downloaded']} bytes)")
        else:
            fail_count += 1
            print(f"FAILED: {res.get('error')}")

    summary = {
        "download_timestamp": datetime.now(timezone.utc).isoformat(),
        "dest_dir": str(dest_dir),
        "total_requested": len(items_to_download),
        "successful_downloads": success_count,
        "already_existed": exists_count,
        "failed_downloads": fail_count,
        "records": results,
    }

    manifest_path = dest_dir / "download_log.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[SUMMARY] Complete: {success_count} downloaded, {exists_count} existing, {fail_count} failed.")
    print(f"[SUMMARY] Download log written to {manifest_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official CWRU Bearing Data Center MAT recordings.")
    parser.add_argument("--dest-dir", type=Path, default=DEFAULT_CWRU_DIR, help="Destination directory outside Git")
    parser.add_argument("--file-ids", nargs="*", help="Optional specific file IDs to download (e.g. 97 105)")
    parser.add_argument("--force", action="store_true", help="Force re-download of existing files")
    parser.add_argument("--timeout", type=int, default=30, help="Socket timeout in seconds")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    download_all_cwru(
        dest_dir=args.dest_dir,
        file_ids=args.file_ids,
        force=args.force,
        timeout_seconds=args.timeout,
    )


if __name__ == "__main__":
    main()
