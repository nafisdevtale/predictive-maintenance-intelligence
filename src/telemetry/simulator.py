"""
Deterministic Telemetry Simulator Engine (Stage 4A).
Generates multi-modal industrial vibration, temperature, and tachometer signals
across 7 physical machinery conditions with strict random seed reproducibility.
"""

from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.telemetry.models import (
    TelemetryBatch,
    ScalarReading,
    TelemetrySourceType,
    MeasurementType,
    utc_now_iso,
)


class SimulationCondition(str, Enum):
    STABLE_BASELINE = "STABLE_BASELINE"
    INCREASED_AMPLITUDE = "INCREASED_AMPLITUDE"
    INCREASED_PERIODIC_VIBRATION = "INCREASED_PERIODIC_VIBRATION"
    IMPULSIVE_DISTURBANCES = "IMPULSIVE_DISTURBANCES"
    FREQUENCY_SHIFTED_VIBRATION = "FREQUENCY_SHIFTED_VIBRATION"
    INTERMITTENT_SAMPLING_GAPS = "INTERMITTENT_SAMPLING_GAPS"
    SENSOR_DISCONNECTION = "SENSOR_DISCONNECTION"


class TelemetrySimulator:
    """
    Deterministic telemetry stream generator.
    Produces realistic industrial accelerometer waveforms and operating conditions.
    """

    def __init__(
        self,
        asset_id: str = "PUMP-01",
        sensor_id: str = "ACCEL-PUMP-01-DE",
        sample_rate_hz: float = 2048.0,
        batch_size_samples: int = 512,
        seed: int = 42,
    ) -> None:
        self.asset_id = asset_id
        self.sensor_id = sensor_id
        self.sample_rate_hz = sample_rate_hz
        self.batch_size = batch_size_samples
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        self.sequence_number = 0
        self.time_offset = 0.0
        self.nominal_rpm = 1770.0
        self.current_condition = SimulationCondition.STABLE_BASELINE

    def set_condition(self, condition: SimulationCondition) -> None:
        """Sets the active machinery simulation condition."""
        self.current_condition = condition

    def reset_seed(self, seed: Optional[int] = None) -> None:
        """Resets the pseudo-random generator for strict reproducibility."""
        if seed is not None:
            self.seed = seed
        self.rng = np.random.RandomState(self.seed)
        self.sequence_number = 0
        self.time_offset = 0.0

    def step(self) -> Tuple[TelemetryBatch, List[ScalarReading]]:
        """
        Advances the simulation by one batch interval.
        Returns a TelemetryBatch (vibration) and associated scalar readings (temperature, speed).
        """
        t = np.linspace(
            self.time_offset,
            self.time_offset + (self.batch_size / self.sample_rate_hz),
            self.batch_size,
            endpoint=False,
        )
        self.time_offset += self.batch_size / self.sample_rate_hz

        shaft_freq = self.nominal_rpm / 60.0  # ~29.5 Hz
        cond = self.current_condition

        # 1. Sequence handling (condition 6: intermittent sampling gaps)
        seq = self.sequence_number
        if cond == SimulationCondition.INTERMITTENT_SAMPLING_GAPS:
            # Randomly jump sequence number to simulate packet loss
            if self.rng.rand() < 0.2:
                seq += self.rng.randint(2, 5)
        self.sequence_number = seq + 1

        # 2. Waveform generation based on condition
        if cond == SimulationCondition.SENSOR_DISCONNECTION:
            # Sensor disconnected: flatline low-level electrical noise (~1 mV)
            waveform = self.rng.normal(0.0, 0.001, self.batch_size)
            temp_c = 22.0
            rpm = 0.0

        elif cond == SimulationCondition.STABLE_BASELINE:
            # Baseline: 1X shaft harmonic + small 2X harmonic + Gaussian noise
            v_1x = 0.08 * np.sin(2.0 * np.pi * shaft_freq * t)
            v_2x = 0.03 * np.sin(2.0 * np.pi * (2.0 * shaft_freq) * t)
            noise = self.rng.normal(0.0, 0.04, self.batch_size)
            waveform = v_1x + v_2x + noise
            temp_c = 42.0 + float(self.rng.normal(0.0, 0.2))
            rpm = self.nominal_rpm + float(self.rng.normal(0.0, 2.0))

        elif cond == SimulationCondition.INCREASED_AMPLITUDE:
            # High unbalance: strong 1X component (3.5x baseline)
            v_1x = 0.28 * np.sin(2.0 * np.pi * shaft_freq * t)
            v_2x = 0.06 * np.sin(2.0 * np.pi * (2.0 * shaft_freq) * t)
            noise = self.rng.normal(0.0, 0.06, self.batch_size)
            waveform = v_1x + v_2x + noise
            temp_c = 49.5 + float(self.rng.normal(0.0, 0.3))
            rpm = self.nominal_rpm + float(self.rng.normal(0.0, 3.0))

        elif cond == SimulationCondition.INCREASED_PERIODIC_VIBRATION:
            # Misalignment / looseness: strong 1X, 2X, 3X, 4X harmonics
            v_harm = (
                0.15 * np.sin(2.0 * np.pi * shaft_freq * t)
                + 0.18 * np.sin(2.0 * np.pi * (2.0 * shaft_freq) * t)
                + 0.12 * np.sin(2.0 * np.pi * (3.0 * shaft_freq) * t)
                + 0.08 * np.sin(2.0 * np.pi * (4.0 * shaft_freq) * t)
            )
            noise = self.rng.normal(0.0, 0.05, self.batch_size)
            waveform = v_harm + noise
            temp_c = 54.0 + float(self.rng.normal(0.0, 0.4))
            rpm = self.nominal_rpm + float(self.rng.normal(0.0, 4.0))

        elif cond == SimulationCondition.IMPULSIVE_DISTURBANCES:
            # Bearing defect impact pulses decaying exponentially
            base = 0.08 * np.sin(2.0 * np.pi * shaft_freq * t) + self.rng.normal(0.0, 0.04, self.batch_size)
            # Add periodic impact spikes (~120 Hz impact frequency)
            f_impact = 124.0
            pulse_train = np.zeros(self.batch_size)
            period_samples = int(self.sample_rate_hz / f_impact)
            if period_samples > 0:
                for idx in range(0, self.batch_size, period_samples):
                    decay_len = min(64, self.batch_size - idx)
                    decay = np.exp(-np.linspace(0, 5, decay_len)) * np.sin(2.0 * np.pi * 800.0 * np.linspace(0, 0.03, decay_len))
                    pulse_train[idx : idx + decay_len] += 0.45 * decay
            waveform = base + pulse_train
            temp_c = 58.5 + float(self.rng.normal(0.0, 0.5))
            rpm = self.nominal_rpm + float(self.rng.normal(0.0, 3.0))

        elif cond == SimulationCondition.FREQUENCY_SHIFTED_VIBRATION:
            # Higher motor speed or structural resonance shift
            shifted_shaft = shaft_freq * 1.35  # ~40 Hz
            v_shifted = 0.14 * np.sin(2.0 * np.pi * shifted_shaft * t)
            v_res = 0.20 * np.sin(2.0 * np.pi * 650.0 * t)  # 650 Hz resonance excitation
            noise = self.rng.normal(0.0, 0.05, self.batch_size)
            waveform = v_shifted + v_res + noise
            temp_c = 61.2 + float(self.rng.normal(0.0, 0.5))
            rpm = self.nominal_rpm * 1.35

        else:
            # Fallback baseline
            waveform = 0.08 * np.sin(2.0 * np.pi * shaft_freq * t) + self.rng.normal(0.0, 0.04, self.batch_size)
            temp_c = 42.0
            rpm = self.nominal_rpm

        # Create batch
        batch = TelemetryBatch(
            asset_id=self.asset_id,
            sensor_id=self.sensor_id,
            sequence_number=seq,
            captured_at=utc_now_iso(),
            received_at=utc_now_iso(),
            sample_rate_hz=self.sample_rate_hz,
            measurement_unit="g",
            source_type=TelemetrySourceType.SIMULATED,
            sample_count=len(waveform),
            samples=[round(float(s), 6) for s in waveform],
        )

        # Create scalar readings
        readings = [
            ScalarReading(
                asset_id=self.asset_id,
                sensor_id=f"TEMP-{self.asset_id}",
                measurement_type=MeasurementType.TEMPERATURE,
                measurement_unit="degC",
                value=round(temp_c, 2),
                source_type=TelemetrySourceType.SIMULATED,
            ),
            ScalarReading(
                asset_id=self.asset_id,
                sensor_id=f"TACH-{self.asset_id}",
                measurement_type=MeasurementType.ROTATIONAL_SPEED,
                measurement_unit="rpm",
                value=round(rpm, 1),
                source_type=TelemetrySourceType.SIMULATED,
            ),
        ]

        return batch, readings
