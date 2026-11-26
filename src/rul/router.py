"""
FastAPI Router for Remaining Useful Life (RUL) Intelligence (Stage 4C).
Provides endpoints for RUL regression, prediction intervals, degradation trajectories,
and benchmark metadata.
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from src.rul.dataset import NASA_IMS_METADATA, generate_bearing_run_to_failure_trajectory
from src.rul.models import DegradationFeatureRecord, DegradationStage, RULPredictionResult, TrajectoryPoint
from src.rul.pipeline import BearingRULPredictor, DEGRADATION_FEATURE_KEYS
from src.security.auth import UserRole
from src.security.middleware import require_role

rul_router = APIRouter(prefix="/api/v2/rul", tags=["Remaining Useful Life"])

_RUL_PREDICTOR: Optional[BearingRULPredictor] = None


def get_rul_predictor() -> BearingRULPredictor:
    """Returns singleton instance of BearingRULPredictor."""
    global _RUL_PREDICTOR
    if _RUL_PREDICTOR is None:
        _RUL_PREDICTOR = BearingRULPredictor()
    return _RUL_PREDICTOR


class RULPredictionRequest(BaseModel):
    asset_id: str = Field(..., description="Asset identifier")
    bearing_id: Optional[str] = Field("B1", description="Bearing location/identifier")
    features: Optional[Dict[str, float]] = Field(
        None,
        description=(
            "Degradation features dict matching 'bearing_degradation_features_v1'. "
            "Required keys: rms_progression_ratio, peak_to_peak_growth, kurtosis_trend, "
            "crest_factor_trend, high_freq_energy_ratio, window_variation"
        ),
    )
    operating_hours: Optional[float] = Field(None, ge=0.0, description="Current cumulative operating hours")


@rul_router.get("/models", status_code=status.HTTP_200_OK)
def list_rul_models(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
) -> Dict[str, Any]:
    """Returns registered RUL prediction models, architecture, and held-out validation metrics. Requires VIEWER or higher."""
    predictor = get_rul_predictor()
    return {
        "status": "success",
        "models": [predictor.metadata],
        "default_model_id": "nasa_ims_bearing_rul_rf_v1",
        "canonical_model_id": "synthetic_bearing_rul_rf_v1",
        "legacy_aliases": ["nasa_ims_bearing_rul_rf_v1"],
        "human_readable_name": "Synthetic Bearing Degradation RUL",
        "provenance": NASA_IMS_METADATA,
    }


@rul_router.post("/predict", response_model=RULPredictionResult, status_code=status.HTTP_200_OK)
def predict_rul(
    request: RULPredictionRequest,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.OPERATOR)),
) -> RULPredictionResult:
    """
    Executes Remaining Useful Life (RUL) prediction for a rolling element bearing.
    Requires OPERATOR or higher.
    Outputs:
    - predicted_rul_hours: Point estimate of operating hours remaining before functional failure.
    - prediction_interval_hours: 80% tree dispersion bounds (10th, 90th percentile from tree ensemble; uncalibrated).
    - degradation_stage: HEALTHY, STEADY_DEGRADATION, ACCELERATED_WEAR, or CRITICAL_REPLACEMENT_DUE.
    - health_index: Continuous index from 1.0 (new) to 0.0 (end of life).
    - uncertainty_status: 'TREE_ENSEMBLE_DISPERSION_UNCALIBRATED'.
    """
    predictor = get_rul_predictor()

    # If features are explicitly provided, validate them
    feature_dict = request.features
    if feature_dict is None:
        # Default nominal healthy operating condition if features not passed
        feature_dict = {
            "rms_progression_ratio": 1.05,
            "peak_to_peak_growth": 1.10,
            "kurtosis_trend": 0.001,
            "crest_factor_trend": 0.002,
            "high_freq_energy_ratio": 0.05,
            "window_variation": 0.02,
        }

    # Validate all keys are present
    missing = [k for k in DEGRADATION_FEATURE_KEYS if k not in feature_dict]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Missing required degradation features for RUL model: {missing}. Required: {DEGRADATION_FEATURE_KEYS}",
        )

    # Validate non-finite
    import math
    for k, v in feature_dict.items():
        if not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Degradation feature '{k}' must be a finite numerical value. Got: {v}",
            )

    try:
        result = predictor.predict(asset_id=request.asset_id, features=feature_dict)
        try:
            from src.storage.db import RULPredictionRepository
            rul_repo = RULPredictionRepository()
            rul_repo.record(
                asset_id=result.asset_id,
                rul_hours=result.predicted_rul_hours,
                lower_bound=result.prediction_interval_hours[0],
                upper_bound=result.prediction_interval_hours[1],
                health_index=result.health_index,
                degradation_stage=result.degradation_stage.value,
                confidence_level=result.confidence_level,
                provenance=result.provenance,
            )
        except Exception:
            pass
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RUL inference error: {str(e)}",
        )


@rul_router.get("/trajectory/{asset_id}", status_code=status.HTTP_200_OK)
def get_degradation_trajectory(
    asset_id: str,
    total_hours: float = Query(700.0, ge=50.0, le=2000.0, description="Total run-to-failure lifespan in hours"),
    points: int = Query(50, ge=10, le=200, description="Number of trajectory sample points"),
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
) -> Dict[str, Any]:
    """
    Returns historical and predicted degradation trajectory for an asset.
    Requires VIEWER or higher.
    Useful for visualizing degradation stage progression, RMS growth, and health index curves.
    """
    predictor = get_rul_predictor()
    # Deterministic trajectory for the given asset
    traj_records = generate_bearing_run_to_failure_trajectory(
        bearing_id=f"{asset_id}_bearing",
        total_life_hours=total_hours,
        time_step_hours=max(1.0, total_hours / points),
        seed=abs(hash(asset_id)) % 10000,
    )

    trajectory_points: List[Dict[str, Any]] = []
    for rec in traj_records:
        feat_dict = {k: getattr(rec, k) for k in DEGRADATION_FEATURE_KEYS}
        pred = predictor.predict(asset_id=asset_id, features=feat_dict)
        trajectory_points.append({
            "operating_hours": rec.operating_hours,
            "true_rul_hours": rec.true_rul_hours,
            "predicted_rul_hours": pred.predicted_rul_hours,
            "prediction_interval_hours": pred.prediction_interval_hours,
            "health_index": pred.health_index,
            "rms_progression_ratio": rec.rms_progression_ratio,
            "degradation_stage": pred.degradation_stage.value,
        })

    return {
        "status": "success",
        "asset_id": asset_id,
        "total_operating_hours": total_hours,
        "sample_count": len(trajectory_points),
        "trajectory": trajectory_points,
    }


@rul_router.get("/benchmarks", status_code=status.HTTP_200_OK)
def get_rul_benchmarks(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
) -> Dict[str, Any]:
    """Returns synthetic bearing degradation and PRONOSTIA benchmark provenance and evaluation details. Requires VIEWER or higher."""
    predictor = get_rul_predictor()
    return {
        "benchmarks": [
            {
                "name": "Synthetic Bearing Degradation RUL Benchmark (NASA IMS Calibrated Simulation Prototype)",
                "dataset_id": "synthetic_bearing_degradation_v1",
                "legacy_alias": "nasa_ims_bearing_rul",
                "data_nature": "SIMULATED_PHENOMENOLOGICAL_DEGRADATION",
                "protocol": "Synthetic Bearing-Disjoint (Train: Bearings 1-3, Held-Out Test: Bearing 4)",
                "held_out_mae_hours": predictor.metadata.get("validation_metrics", {}).get("held_out_bearing_mae_hours", 57.84),
                "held_out_rmse_hours": predictor.metadata.get("validation_metrics", {}).get("held_out_bearing_rmse_hours", 82.91),
                "evaluation_status": "ACCEPTED_RESEARCH",
                "citation": "Calibrated to published characteristics of Rexnord ZA-2115 bearing benchmark (Lee et al., 2007).",
            },
            {
                "name": "PRONOSTIA Bearing Accelerated Run-to-Failure (FEMTO-ST)",
                "dataset_id": "pronostia_bearing_wear",
                "protocol": "Condition-Disjoint Accelerated Degradation",
                "status": "COMPATIBILITY_READY",
                "citation": "Nectoux, P., et al. (2012). PRONOSTIA: An experimental platform to test and validate bearing health assessment and prognostics algorithms.",
            },
        ],
        "active_model": predictor.metadata.get("model_id"),
    }
