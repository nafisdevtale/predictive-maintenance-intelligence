"""
Remaining Useful Life (RUL) Data Contracts and Pydantic Models (Stage 4C).
Defines schemas for run-to-failure degradation trajectories, degradation feature vectors,
and probabilistic RUL prediction results.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import uuid
from pydantic import BaseModel, ConfigDict, Field


class DegradationStage(str, Enum):
    HEALTHY = "HEALTHY"
    STEADY_DEGRADATION = "STEADY_DEGRADATION"
    ACCELERATED_WEAR = "ACCELERATED_WEAR"
    CRITICAL_REPLACEMENT_DUE = "CRITICAL_REPLACEMENT_DUE"


class RULPredictionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction_id: str = Field(default_factory=lambda: f"rul_{uuid.uuid4().hex[:12]}")
    asset_id: str
    model_id: str = "synthetic_bearing_rul_rf_v1"
    model_version: str = "1.0.0"
    model_track_id: str = "bearing_rul_estimation"
    predicted_rul_hours: float = Field(..., ge=0.0, description="Point estimate of remaining operating hours")
    prediction_interval_hours: Tuple[float, float] = Field(
        ..., description="(lower_80pct_bound, upper_80pct_bound) prediction interval"
    )
    unit: str = "hours"
    degradation_stage: DegradationStage
    health_index: float = Field(..., ge=0.0, le=1.0, description="Condition health index from 1.0 (new) to 0.0 (end-of-life)")
    uncertainty_status: str = Field(
        "TREE_ENSEMBLE_DISPERSION_UNCALIBRATED",
        description="Disclosure of uncertainty estimation method: uncalibrated 10th-90th percentile tree ensemble dispersion"
    )
    data_quality_status: str = "GOOD"
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provenance: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class DegradationFeatureRecord(BaseModel):
    """
    Schema: 'bearing_degradation_features_v1'.
    Tracks temporal progression of degradation indicators along a run-to-failure trajectory.
    """
    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(default_factory=lambda: f"deg_{uuid.uuid4().hex[:12]}")
    asset_id: str
    bearing_id: str
    operating_hours: float = Field(..., ge=0.0)
    rms_progression_ratio: float = Field(..., ge=0.0, description="Current RMS / baseline initial RMS")
    peak_to_peak_growth: float = Field(..., ge=0.0, description="Current P2P / baseline initial P2P")
    kurtosis_trend: float = Field(..., description="Trend gradient of kurtosis over recent history")
    crest_factor_trend: float = Field(..., description="Trend gradient of crest factor")
    high_freq_energy_ratio: float = Field(..., ge=0.0, le=1.0, description="Ratio of high-frequency defect power to total")
    window_variation: float = Field(..., ge=0.0, description="Standard deviation across successive window RMS")
    true_rul_hours: Optional[float] = Field(None, ge=0.0, description="Ground truth RUL if known from run-to-failure run")


class TrajectoryPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operating_hours: float
    health_index: float
    rms_g: float
    predicted_rul_hours: float
    degradation_stage: DegradationStage
