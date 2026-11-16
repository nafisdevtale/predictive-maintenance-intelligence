"""
Sliding Windowing and Ring Buffer Engine (Stage 4A).
Maintains isolated sensor buffers, applies stride/overlap window slicing,
enforces configurable aggregate and per-sensor memory budgets with backpressure,
and produces standardized VibrationWindow objects for feature extraction.
"""

from typing import Dict, List, Optional, Tuple
from collections import deque
import os
import numpy as np

from src.telemetry.models import TelemetryBatch, VibrationWindow, TelemetrySourceType, utc_now_iso
from src.telemetry.features import normalize_acceleration_samples

# Memory sizing constants
DEFAULT_MAX_BUFFER_SAMPLES: int = int(os.environ.get("MAX_SENSOR_BUFFER_SAMPLES", "4096"))
DEFAULT_MAX_TOTAL_MEMORY_BYTES: int = int(os.environ.get("MAX_BUFFER_MEMORY_BYTES", str(50 * 1024 * 1024)))  # 50 MB


class BufferMemoryBudgetExceededError(RuntimeError):
    """Raised when incoming telemetry exceeds aggregate or per-sensor buffer memory allocation."""
    pass


class SensorWindowBuffer:
    """
    In-memory isolated ring buffer for a single sensor channel.
    Emits sliding windows with configurable overlap.
    """

    def __init__(
        self,
        asset_id: str,
        sensor_id: str,
        window_size_samples: int = 2048,
        overlap_ratio: float = 0.5,
        max_buffer_samples: int = DEFAULT_MAX_BUFFER_SAMPLES,
    ) -> None:
        self.asset_id = asset_id
        self.sensor_id = sensor_id
        self.window_size = window_size_samples
        self.overlap_ratio = min(max(0.0, overlap_ratio), 0.9)
        self.stride = max(1, int(self.window_size * (1.0 - self.overlap_ratio)))
        self.max_buffer = max_buffer_samples

        self._buffer: deque = deque(maxlen=max_buffer_samples)
        self._sample_timestamps: deque = deque(maxlen=max_buffer_samples)
        self.window_counter: int = 0
        self.last_sample_rate_hz: float = 2048.0
        self.last_source_type: TelemetrySourceType = TelemetrySourceType.LIVE

    def get_memory_usage_bytes(self) -> int:
        """
        Calculates realistic memory footprint of this sensor buffer including
        float64 values, deque node pointers, timestamp references, and metadata.
        """
        n = len(self._buffer)
        # 8 bytes per float64 + ~24 bytes Python float object & deque pointer
        # ~56 bytes per ISO timestamp string reference in deque
        # ~1024 bytes per buffer container instance metadata
        return int(n * 88 + 1024)

    def append_batch(self, batch: TelemetryBatch) -> List[VibrationWindow]:
        """
        Normalizes batch samples to 'g', appends to ring buffer,
        and generates complete VibrationWindow instances when enough samples accumulate.
        """
        # Normalize incoming samples to canonical 'g'
        norm_samples = normalize_acceleration_samples(batch.samples, batch.measurement_unit)
        self.last_sample_rate_hz = batch.sample_rate_hz
        self.last_source_type = batch.source_type

        # Add samples to buffer
        for s in norm_samples:
            self._buffer.append(float(s))
            self._sample_timestamps.append(batch.captured_at)

        # Generate windows
        windows: List[VibrationWindow] = []
        while len(self._buffer) >= self.window_size:
            # Extract window_size samples
            w_samples = [self._buffer[i] for i in range(self.window_size)]
            w_start = self._sample_timestamps[0]
            w_end = self._sample_timestamps[self.window_size - 1]

            window = VibrationWindow(
                asset_id=self.asset_id,
                sensor_id=self.sensor_id,
                window_index=self.window_counter,
                start_time=w_start,
                end_time=w_end,
                sample_count=self.window_size,
                sample_rate_hz=self.last_sample_rate_hz,
                measurement_unit="g",
                samples=w_samples,
                source_type=self.last_source_type,
            )
            windows.append(window)
            self.window_counter += 1

            # Slide buffer by stride
            for _ in range(min(self.stride, len(self._buffer))):
                self._buffer.popleft()
                if self._sample_timestamps:
                    self._sample_timestamps.popleft()

        return windows

    @property
    def buffered_samples(self) -> int:
        return len(self._buffer)


class TelemetryBufferManager:
    """
    Global manager for per-channel sliding window buffers.
    Enforces aggregate memory ceilings and provides telemetry backpressure.
    """

    def __init__(
        self,
        max_total_memory_bytes: Optional[int] = None,
        max_buffer_samples_per_sensor: Optional[int] = None,
    ) -> None:
        self.buffers: Dict[Tuple[str, str], SensorWindowBuffer] = {}
        self.max_total_memory_bytes: int = (
            max_total_memory_bytes
            if max_total_memory_bytes is not None
            else DEFAULT_MAX_TOTAL_MEMORY_BYTES
        )
        self.max_buffer_samples_per_sensor: int = (
            max_buffer_samples_per_sensor
            if max_buffer_samples_per_sensor is not None
            else DEFAULT_MAX_BUFFER_SAMPLES
        )

    def get_or_create_buffer(
        self,
        asset_id: str,
        sensor_id: str,
        window_size_samples: int = 2048,
        overlap_ratio: float = 0.5,
    ) -> SensorWindowBuffer:
        key = (asset_id, sensor_id)
        if key not in self.buffers:
            self.buffers[key] = SensorWindowBuffer(
                asset_id=asset_id,
                sensor_id=sensor_id,
                window_size_samples=window_size_samples,
                overlap_ratio=overlap_ratio,
                max_buffer_samples=self.max_buffer_samples_per_sensor,
            )
        return self.buffers[key]

    def ingest_batch(self, batch: TelemetryBatch) -> List[VibrationWindow]:
        """
        Ingests telemetry batch with aggregate memory budget validation.
        Raises BufferMemoryBudgetExceededError if adding the batch would breach the memory cap.
        """
        estimated_new_bytes = len(batch.samples) * 88
        current_usage = self.get_total_memory_usage_bytes()

        if current_usage + estimated_new_bytes > self.max_total_memory_bytes:
            raise BufferMemoryBudgetExceededError(
                f"Aggregate buffer memory budget exceeded: current={current_usage} bytes, "
                f"requested={estimated_new_bytes} bytes, limit={self.max_total_memory_bytes} bytes. "
                "Applying ingestion backpressure."
            )

        buf = self.get_or_create_buffer(batch.asset_id, batch.sensor_id)
        return buf.append_batch(batch)

    def get_total_memory_usage_bytes(self) -> int:
        """Sums realistic memory usage across all active channel buffers."""
        return sum(buf.get_memory_usage_bytes() for buf in self.buffers.values())

    def clear(self) -> None:
        """Clears all sensor buffers."""
        self.buffers.clear()

