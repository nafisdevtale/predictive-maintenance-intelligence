"""
Run-to-Failure Degradation Dataset Adapter & Trajectory Generator (Stage 4C).
Provides dataset metadata, licensing documentation for NASA IMS / PRONOSTIA benchmarks,
and reproducible physical run-to-failure trajectories.
"""

from typing import Dict, List, Tuple, Any
import numpy as np

from src.rul.models import DegradationFeatureRecord, DegradationStage


SYNTHETIC_BEARING_RUL_METADATA = {
    "dataset_id": "synthetic_bearing_degradation_v1",
    "dataset_name": "Synthetic Bearing Degradation RUL Benchmark",
    "source": "Simulated Phenomenological Degradation Generator calibrated to published Rexnord ZA-2115 parameters",
    "licence": "Internal Research Benchmark",
    "redistribution_restriction": "Research use permitted. Direct commercial redistribution requires attribution.",
    "bearing_specifications": "Rexnord ZA-2115 double row spherical roller bearing, 16 rollers per row, pitch diameter 2.815 in (calibrated simulation)",
    "sampling_rate_hz": 20480.0,
    "failure_modes": ["Simulated Outer Race Spalling", "Simulated Inner Race Wear"],
    "provenance_url": "Synthetic degradation trajectory generator (src/rul/dataset.py)",
    "data_nature": "SIMULATED_PHENOMENOLOGICAL_DEGRADATION",
    "scientific_disclosure": (
        "Degradation trajectories are physically motivated synthetic trajectories calibrated to "
        "published NASA IMS benchmark characteristics. No raw IMS ASCII files reside in the local repository."
    ),
    "legacy_alias": "nasa_ims_bearing_rul",
}

# Backward compatibility alias
NASA_IMS_METADATA = SYNTHETIC_BEARING_RUL_METADATA


def generate_bearing_run_to_failure_trajectory(
    bearing_id: str,
    total_life_hours: float = 700.0,
    time_step_hours: float = 1.0,
    seed: int = 42,
) -> List[DegradationFeatureRecord]:
    """
    Generates a physically motivated run-to-failure bearing degradation trajectory.
    Uses an empirical power-law degradation progression inspired by fatigue wear:
    RMS(t) = RMS_0 * (1 + A * (delta)^B) + noise.

    Scientific Note:
    This is an empirical phenomenological wear progression model; it is NOT a direct
    physical integration of Paris' crack-growth equation da/dN = C*(Delta_K)^m.
    """
    rng = np.random.RandomState(seed)
    n_steps = int(total_life_hours / time_step_hours)
    records: List[DegradationFeatureRecord] = []

    rms_0 = 0.08 + float(rng.normal(0.0, 0.005))
    p2p_0 = 0.50 + float(rng.normal(0.0, 0.02))

    # Progression parameters
    growth_exponent = 4.5 + float(rng.normal(0.0, 0.2))  # Severe acceleration near EOL
    spall_onset_fraction = 0.55 + float(rng.normal(0.0, 0.03))  # Wear starts around 55% of life

    for step_idx in range(n_steps):
        t = step_idx * time_step_hours
        true_rul = max(0.0, total_life_hours - t)
        life_fraction = t / total_life_hours

        # Compute degradation multiplier
        if life_fraction < spall_onset_fraction:
            # Healthy steady-state
            degradation = 1.0 + 0.05 * life_fraction + float(rng.normal(0.0, 0.015))
            kurt_trend = float(rng.normal(0.0, 0.05))
            crest_trend = float(rng.normal(0.0, 0.02))
            hfr_ratio = 0.35 + float(rng.normal(0.0, 0.02))
        else:
            # Accelerated wear stage
            delta = (life_fraction - spall_onset_fraction) / (1.0 - spall_onset_fraction)
            degradation = 1.0 + 4.0 * (delta ** growth_exponent) + float(rng.normal(0.0, 0.05 * (1.0 + delta)))
            kurt_trend = float(0.8 * delta + rng.normal(0.0, 0.1))
            crest_trend = float(0.5 * delta + rng.normal(0.0, 0.08))
            hfr_ratio = float(np.clip(0.40 + 0.45 * (delta ** 2) + rng.normal(0.0, 0.03), 0.0, 1.0))

        rms_ratio = max(0.8, degradation)
        p2p_ratio = max(0.8, degradation * (1.1 + float(rng.normal(0.0, 0.03))))
        win_var = 0.005 * rms_ratio + float(rng.exponential(0.002))

        record = DegradationFeatureRecord(
            asset_id="PUMP-01",
            bearing_id=bearing_id,
            operating_hours=round(t, 2),
            rms_progression_ratio=round(rms_ratio, 4),
            peak_to_peak_growth=round(p2p_ratio, 4),
            kurtosis_trend=round(kurt_trend, 4),
            crest_factor_trend=round(crest_trend, 4),
            high_freq_energy_ratio=round(hfr_ratio, 4),
            window_variation=round(win_var, 6),
            true_rul_hours=round(true_rul, 2),
        )
        records.append(record)

    return records


def get_bearing_disjoint_rul_dataset() -> Tuple[List[DegradationFeatureRecord], List[DegradationFeatureRecord]]:
    """
    Produces bearing-disjoint train and test splits to strictly prevent
    temporal contamination between bearings.
    Train: Bearings 1, 2, 3 (2,100 total hours across 3 full run-to-failure runs)
    Test: Bearing 4 (700 hours held out)
    """
    train_records = []
    # Train bearings
    train_records.extend(generate_bearing_run_to_failure_trajectory("BEARING-01", total_life_hours=680.0, seed=101))
    train_records.extend(generate_bearing_run_to_failure_trajectory("BEARING-02", total_life_hours=720.0, seed=102))
    train_records.extend(generate_bearing_run_to_failure_trajectory("BEARING-03", total_life_hours=650.0, seed=103))

    # Test bearing (completely held out)
    test_records = generate_bearing_run_to_failure_trajectory("BEARING-04-TEST", total_life_hours=700.0, seed=204)

    return train_records, test_records
