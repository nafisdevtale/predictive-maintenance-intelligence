"""
Operational Vibration Feature Extraction Engine (Stage 4A).
Extracts canonical 12-feature representation for operational condition monitoring
under schema 'operational_vibration_features_v1'.
"""

from typing import Dict, Union, List
import numpy as np
from scipy import stats

from src.telemetry.models import OperationalFeatureRecord, VibrationWindow, TelemetrySourceType

EPSILON = 1e-12
G_STANDARD = 9.80665  # m/s^2 to g conversion factor


def normalize_acceleration_samples(samples: Union[List[float], np.ndarray], unit: str) -> np.ndarray:
    """
    Normalizes acceleration samples into canonical engineering unit 'g'.
    Supports 'g' and 'm/s^2'.
    """
    arr = np.asarray(samples, dtype=np.float64)
    unit_clean = unit.strip().lower()
    if unit_clean in ("g", "gravity"):
        return arr
    elif unit_clean in ("m/s^2", "m/s2", "ms-2"):
        return arr / G_STANDARD
    else:
        raise ValueError(f"Unsupported acceleration unit '{unit}'. Must be 'g' or 'm/s^2'.")


def extract_operational_vibration_features(
    samples: Union[List[float], np.ndarray],
    sample_rate_hz: float,
    asset_id: str = "ASSET-01",
    sensor_id: str = "SENSOR-01",
    window_id: str = "win_001",
    source_type: TelemetrySourceType = TelemetrySourceType.LIVE,
) -> OperationalFeatureRecord:
    """
    Extracts 12 operational time- and frequency-domain vibration features.
    Guarantees mathematical boundaries (e.g. crest factor >= 1.0, Pearson kurtosis >= 1.0).
    """
    x = np.asarray(samples, dtype=np.float64)
    n = len(x)
    if n < 8:
        raise ValueError(f"Insufficient samples for vibration feature extraction (got {n}, need at least 8).")
    if sample_rate_hz <= 0:
        raise ValueError(f"Sample rate must be positive, got {sample_rate_hz} Hz.")

    # -------------------------------------------------------------
    # Time-Domain Statistical Metrics
    # -------------------------------------------------------------
    # 1. RMS
    rms = float(np.sqrt(np.mean(x**2)))

    # 2. Mean absolute
    abs_x = np.abs(x)
    mean_abs = float(np.mean(abs_x))

    # 3. Peak absolute
    peak_abs = float(np.max(abs_x))

    # 4. Peak-to-peak
    p2p = float(np.ptp(x))

    # Variance and moments
    var_val = float(np.var(x))

    if var_val < EPSILON:
        # Constant / zero-variance signal
        skew = 0.0
        kurt = 3.0
    else:
        skew = float(stats.skew(x, bias=True))
        kurt_val = float(stats.kurtosis(x, fisher=False, bias=True))
        kurt = max(1.0, kurt_val)

    # Dimensionless factors (mathematical lower bound = 1.0)
    crest = max(1.0, peak_abs / (rms + EPSILON))
    shape = max(1.0, rms / (mean_abs + EPSILON))
    impulse = max(1.0, peak_abs / (mean_abs + EPSILON))

    # -------------------------------------------------------------
    # Frequency-Domain Spectral Metrics
    # -------------------------------------------------------------
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate_hz)
    X = np.fft.rfft(x)
    P = np.abs(X)**2

    total_power = float(np.sum(P))
    if total_power < EPSILON:
        dom_freq = 0.0
        centroid = 0.0
        spread = 0.0
    else:
        dom_idx = int(np.argmax(P))
        dom_freq = float(freqs[dom_idx])
        centroid = float(np.sum(freqs * P) / total_power)
        spread = float(np.sqrt(np.sum(((freqs - centroid)**2) * P) / total_power))

    # Bounded frequency checks
    nyquist = sample_rate_hz / 2.0
    centroid = float(np.clip(centroid, 0.0, nyquist))
    spread = float(np.clip(spread, 0.0, nyquist / 2.0))

    return OperationalFeatureRecord(
        asset_id=asset_id,
        sensor_id=sensor_id,
        window_id=window_id,
        rms_g=rms,
        mean_abs_g=mean_abs,
        peak_abs_g=peak_abs,
        peak_to_peak_g=p2p,
        skewness=skew,
        pearson_kurtosis=kurt,
        crest_factor=crest,
        shape_factor=shape,
        impulse_factor=impulse,
        dominant_frequency_hz=dom_freq,
        spectral_centroid_hz=centroid,
        spectral_spread_hz=spread,
        source_type=source_type,
    )
