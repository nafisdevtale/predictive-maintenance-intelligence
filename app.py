"""
FastAPI application for Predictive Maintenance Intelligence System.
Root entrypoint designed for local execution and serverless Vercel deployment.
Provides stateless condition monitoring, live simulation stepping, and analytical reports.
"""

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import (
    ALL_PREDICTOR_COLUMNS,
    ENABLE_CWRU_RESEARCH_INFERENCE,
    FEATURE_RANGES,
    METRICS_REPORT_PATH,
    OUTPUTS_DIR,
    SAFETY_DISCLAIMER,
)
from src.inference import (
    get_inference_engine,
    resolve_dataset_id,
    resolve_model_id,
    resolve_schema_id,
    resolve_task_id,
    resolve_track_id,
)
from src.models.predictor import ProductionPredictor, get_predictor
from src.telemetry.router import telemetry_router
from src.diagnostics.router import diagnostics_router
from src.rul.router import rul_router
from src.security.auth import UserRole
from src.security.middleware import require_role
from src.security.router import auth_router
from src.observability.metrics import observability_router
from src.registry import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    CompatibilityError,
    DatasetUnavailableError,
    IncompatibleTaskError,
    IncompatibleTrackError,
    MissingValueError,
    ModelUnavailableError,
    SchemaValidationError,
    UnknownDatasetError,
    UnknownModelError,
    UnknownSchemaError,
    get_dataset_registry,
    get_model_registry,
    get_schema_registry,
)
from src.schemas import InferenceRequest
from src.simulator.stream import (
    VALID_MACHINE_TYPES,
    VALID_SCENARIOS,
    init_simulator_state,
    step_simulation,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Enforce strict production security configuration
    from src.security.auth import validate_production_security_configuration
    validate_production_security_configuration()

    # 2. Database validation (verify expected DB exists and tables exist in production)
    from src.storage.db import get_db_engine
    is_prod = (
        os.environ.get("ENVIRONMENT", "").lower() in ("production", "prod")
        or os.environ.get("IS_PRODUCTION", "").lower() in ("true", "1")
    )
    if is_prod:
        # In production, require existing database and verify health with deep integrity check
        engine = get_db_engine(require_existing=True, auto_init=False)
        engine.check_database_health(deep_check=True)
    else:
        # In local dev/test, auto-init if needed
        engine = get_db_engine(auto_init=True)
        engine.check_database_health(deep_check=False)

    # 3. Model registry verification & warm-up
    from src.registry.model_registry import get_model_registry
    m_reg = get_model_registry()
    if not m_reg.list_models():
        raise RuntimeError("No models registered in ModelRegistry during startup.")

    # 4. Telemetry services initialisation
    from src.telemetry.service import get_telemetry_service
    get_telemetry_service()

    yield


is_prod = (
    os.environ.get("ENVIRONMENT", "").lower() in ("production", "prod")
    or os.environ.get("IS_PRODUCTION", "").lower() in ("true", "1")
)

app = FastAPI(
    title="Predictive Maintenance Intelligence API",
    description="Statistical Condition-Based Monitoring and Anomaly Estimation API (UCI AI4I 2020 Benchmark)",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None if is_prod else "/docs",
    redoc_url=None if is_prod else "/redoc",
    openapi_url=None if is_prod else "/openapi.json",
)

# CORS Configuration
# Configurable via environment variable ALLOWED_ORIGINS (comma-separated)
allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
allowed_origins = [orig.strip() for orig in allowed_origins_env.split(",") if orig.strip()]
is_wildcard = "*" in allowed_origins or not allowed_origins
if is_wildcard:
    allowed_origins = ["*"]

# Optional scoped preview deployment regex (strictly scoped to this project's Vercel preview domain pattern)
# Defaults to None to preserve strict explicit allowlisting in production.
preview_cors_enabled = os.environ.get("ENABLE_PREVIEW_CORS", "false").lower() in ("true", "1")
preview_origin_regex = (
    os.environ.get(
        "ALLOWED_ORIGIN_REGEX",
        r"^https:\/\/predictive-maintenance-[a-zA-Z0-9_-]+\.vercel\.app$",
    )
    if preview_cors_enabled
    else None
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=preview_origin_regex,
    allow_credentials=not is_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------------------
# Pydantic Request / Response Schemas
# -------------------------------------------------------------
class SensorInputSchema(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    machine_type: Literal["L", "M", "H"] = Field(..., alias="Type")
    air_temp: float = Field(..., alias="Air temperature [K]", ge=250.0, le=350.0, allow_inf_nan=False)
    process_temp: float = Field(..., alias="Process temperature [K]", ge=250.0, le=350.0, allow_inf_nan=False)
    rotational_speed: float = Field(..., alias="Rotational speed [rpm]", ge=500.0, le=4000.0, allow_inf_nan=False)
    torque: float = Field(..., alias="Torque [Nm]", ge=0.0, le=150.0, allow_inf_nan=False)
    tool_wear: float = Field(..., alias="Tool wear [min]", ge=0.0, le=500.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_ai4i_temperatures(self) -> "SensorInputSchema":
        # AI4I benchmark specific physical constraint: process temp cannot be lower than ambient air temp
        if self.process_temp < self.air_temp:
            raise ValueError(
                "Physical plausibility violation (AI4I benchmark): Process temperature cannot be lower than "
                "ambient Air temperature during active milling operations."
            )
        return self

    def to_reading_dict(self) -> Dict[str, Any]:
        return {
            "Type": self.machine_type,
            "Air temperature [K]": self.air_temp,
            "Process temperature [K]": self.process_temp,
            "Rotational speed [rpm]": self.rotational_speed,
            "Torque [Nm]": self.torque,
            "Tool wear [min]": self.tool_wear,
        }


class SimulatorInitRequest(BaseModel):
    scenario: Literal["normal", "elevated_load", "thermal_stress", "high_tool_wear"] = "normal"
    machine_type: Literal["L", "M", "H"] = "L"
    seed: int = 42


class SimulatorStateSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tick: int = Field(..., ge=0)
    seed: int = Field(...)
    scenario: Literal["normal", "elevated_load", "thermal_stress", "high_tool_wear"]
    machine_type: Literal["L", "M", "H"]
    air_temp: float = Field(..., ge=200.0, le=400.0, allow_inf_nan=False)
    process_temp: float = Field(..., ge=200.0, le=400.0, allow_inf_nan=False)
    rotational_speed: float = Field(..., ge=500.0, le=4500.0, allow_inf_nan=False)
    torque: float = Field(..., ge=0.0, le=150.0, allow_inf_nan=False)
    tool_wear: float = Field(..., ge=0.0, le=500.0, allow_inf_nan=False)
    tool_cycle: int = Field(default=1, ge=1)
    tool_replaced: bool = Field(default=False)

    @model_validator(mode="after")
    def validate_ai4i_temperatures(self) -> "SimulatorStateSchema":
        if self.process_temp < self.air_temp:
            raise ValueError(
                "Physical plausibility violation (AI4I benchmark): Process temperature cannot be lower than "
                "ambient Air temperature during active milling operations."
            )
        return self


class SimulatorStepRequest(BaseModel):
    state: SimulatorStateSchema


# -------------------------------------------------------------
# Endpoints
# -------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": "Predictive Maintenance Intelligence API",
        "status": "online",
        "documentation": "/docs",
        "version": "1.0.0",
        "disclaimer": SAFETY_DISCLAIMER,
    }


@app.get("/health")
def health():
    """Health check endpoint without leaking internal filesystem paths."""
    try:
        predictor = get_predictor()
        model_ready = predictor.pipeline is not None
        model_name = predictor.model_name
    except Exception:
        model_ready = False
        model_name = "Unavailable"

    return {
        "status": "healthy" if model_ready else "degraded",
        "model_ready": model_ready,
        "model_name": model_name,
        "version": "1.0.0",
    }


@app.get("/api/overview")
def get_overview(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns dataset KPIs, class distribution, sensor limits, and model configuration. Requires VIEWER or higher."""
    if not METRICS_REPORT_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Evaluation metrics not found. Run model training first.",
        )

    with open(METRICS_REPORT_PATH, "r") as f:
        metrics_data = json.load(f)

    predictor = get_predictor()

    return {
        "dataset_name": "UCI AI4I 2020 Predictive Maintenance Dataset",
        "doi": "https://doi.org/10.24432/C5HS5C",
        "license": "CC BY 4.0",
        "total_observations": 10000,
        "class_distribution": {
            "normal_count": 9661,
            "failure_count": 339,
            "failure_rate_pct": 3.39,
        },
        "quality_variants": {
            "L (Low)": {"count": 6000, "pct": 60.0},
            "M (Medium)": {"count": 2997, "pct": 29.97},
            "H (High)": {"count": 1003, "pct": 10.03},
        },
        "sensor_specifications": FEATURE_RANGES,
        "selected_model": {
            "model_name": predictor.model_name,
            "decision_threshold": predictor.threshold,
            "warning_threshold": predictor.warning_threshold,
            "warning_threshold_ratio": predictor.warning_threshold_ratio,
            "selection_criterion": "Out-of-fold F2-score maximization on training split",
            "status_policy": {
                "normal_operation": f"score < {predictor.warning_threshold:.3f} (score < {predictor.warning_threshold_ratio:.2f} * cutoff)",
                "attention_advised": f"{predictor.warning_threshold:.3f} <= score < {predictor.threshold:.3f} (heuristic early warning)",
                "maintenance_required": f"score >= {predictor.threshold:.3f} (F2-optimal operational cutoff)",
                "policy_note": "The 0.70 warning multiplier is an operational heuristic for preventative inspection, not a scientifically calibrated probability boundary.",
            },
            "feature_count": len(ALL_PREDICTOR_COLUMNS),
            "features": ALL_PREDICTOR_COLUMNS,
        },
        "synthetic_benchmark_notice": SAFETY_DISCLAIMER,
    }


@app.get("/api/model/metrics")
def get_model_metrics(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns genuine saved out-of-fold and held-out test evaluation metrics. Requires VIEWER or higher."""
    if not METRICS_REPORT_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model metrics report not found.",
        )

    with open(METRICS_REPORT_PATH, "r") as f:
        metrics_data = json.load(f)

    return {
        "dataset_split": metrics_data["dataset_split"],
        "metadata": metrics_data["metadata"],
        "out_of_fold_validation_results": metrics_data["out_of_fold_validation_results"],
        "held_out_test_results": metrics_data["held_out_test_results"],
        "feature_importance_rf": metrics_data.get("feature_importance_rf", {}),
        "feature_coefficients_lr": metrics_data.get("feature_coefficients_lr", {}),
    }


@app.get("/api/statistics")
def get_statistics(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns genuine SciPy non-parametric tests, FDR corrections, and Chi-Square results. Requires VIEWER or higher."""
    stats_path = OUTPUTS_DIR / "statistical_analysis_report.json"
    if not stats_path.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Statistical analysis report not found.",
        )

    with open(stats_path, "r") as f:
        stats_data = json.load(f)

    return stats_data


@app.post("/api/predict")
def predict_telemetry(
    payload: SensorInputSchema,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.OPERATOR)),
):
    """
    Validates sensor inputs and generates model-estimated anomaly scores.
    Requires OPERATOR or higher.
    """
    try:
        predictor = get_predictor()
        reading_dict = payload.to_reading_dict()
        prediction = predictor.predict(reading_dict)[0]
        return prediction
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Inference error: {str(e)}",
        )


@app.post("/api/simulator/initialize")
def initialize_simulator(
    req: SimulatorInitRequest,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.OPERATOR)),
):
    """
    Initializes a new simulator state for the requested scenario and machine type.
    Requires OPERATOR or higher.
    Stateless on the server; the state is returned to the client to manage.
    """
    try:
        state = init_simulator_state(
            scenario=req.scenario,
            machine_type=req.machine_type,
            seed=req.seed,
        )
        return {
            "state": state,
            "scenario": req.scenario,
            "machine_type": req.machine_type,
            "is_simulated": True,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Simulator initialization error: {str(e)}",
        )


@app.post("/api/simulator/step")
def step_simulator(
    req: SimulatorStepRequest,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.OPERATOR)),
):
    """
    Takes client-provided simulator state, steps forward by one tick,
    computes model prediction on the resulting reading, and returns updated state.
    Requires OPERATOR or higher.
    """
    try:
        next_state, sim_output = step_simulation(req.state.model_dump())
        features = sim_output["features"]
        metadata = sim_output["metadata"]

        predictor = get_predictor()
        prediction = predictor.predict(features)[0]

        return {
            "next_state": next_state,
            "reading": features,
            "metadata": metadata,
            "prediction": prediction,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Simulator step error: {str(e)}",
        )


# -------------------------------------------------------------
# Multi-Dataset Architecture V2 Endpoints (Stage 3D)
# -------------------------------------------------------------
class UnifiedInferenceRequestSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., description="Target dataset identifier, e.g. 'ai4i_machine_failure' or 'cwru_bearing'")
    task_id: str = Field(..., description="Task identifier, e.g. 'ai4i_machine_failure_classification', 'cwru_bearing_fault_4class', 'cwru_bearing_fault_3class'")
    model_track_id: Optional[str] = Field(None, description="Optional model track identifier")
    model_id: Optional[str] = Field(None, description="Optional explicit model identifier")
    model_version: Optional[str] = Field(None, description="Optional explicit model version")
    feature_schema_id: Optional[str] = Field(None, description="Optional explicit feature schema identifier")
    feature_schema_version: Optional[str] = Field(None, description="Optional explicit feature schema version")
    preprocessing_version: Optional[str] = Field(None, description="Optional explicit preprocessing version")
    records: Any = Field(..., description="Feature record (dict, list of dicts, or 2D array)")


@app.get("/api/v2/config")
def get_v2_platform_config(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """
    Returns platform multi-dataset configuration, active tracks, and research-mode gating status.
    Requires VIEWER or higher.
    """
    cwru_enabled = os.environ.get("ENABLE_CWRU_RESEARCH_INFERENCE", "false").lower() in ("true", "1")
    return {
        "service": "Predictive Maintenance Intelligence API v2",
        "version": "2.0.0",
        "research_gating": {
            "cwru_research_enabled": cwru_enabled,
            "status": "ACTIVE" if cwru_enabled else "GATED_RESEARCH_ONLY",
            "notice": (
                "CWRU bearing fault inference is governed by research-mode access control. "
                "Models are accepted research benchmarks and require explicit activation."
            ),
        },
        "supported_tracks": [
            {
                "dataset_id": "ai4i_machine_failure",
                "model_track_id": "ai4i_machine_failure",
                "name": "AI4I Machine Failure Telemetry",
                "status": "ACCEPTED_FOR_PRODUCTION",
                "default_task_id": "ai4i_machine_failure_classification",
                "supported_tasks": ["ai4i_machine_failure_classification"],
                "feature_schema_id": "ai4i_tabular_v1",
                "feature_count": 6,
                "research_only": False,
            },
            {
                "dataset_id": "cwru_bearing",
                "model_track_id": "cwru_bearing_fault",
                "name": "CWRU Bearing Fault Vibration",
                "status": "ACCEPTED_RESEARCH",
                "default_task_id": "cwru_bearing_fault_4class",
                "supported_tasks": ["cwru_bearing_fault_4class", "cwru_bearing_fault_3class"],
                "feature_schema_id": "cwru_time_freq_16feat_v1",
                "feature_count": 16,
                "research_only": True,
                "research_inference_enabled": cwru_enabled,
            },
        ],
    }


@app.get("/api/v2/datasets")
def list_v2_datasets(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns registered datasets from the DatasetRegistry. Requires VIEWER or higher."""
    registry = get_dataset_registry()
    datasets = registry.list_datasets()
    return {"datasets": [d.model_dump() for d in datasets]}


@app.get("/api/v2/models")
def list_v2_models(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns registered models from the ModelRegistry. Requires VIEWER or higher."""
    registry = get_model_registry()
    models = registry.list_models()
    return {"models": [m.model_dump() for m in models]}


@app.get("/api/v2/schemas")
def list_v2_schemas(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns registered feature schemas from the FeatureSchemaRegistry. Requires VIEWER or higher."""
    registry = get_schema_registry()
    schemas = registry.list_schemas()
    return {"schemas": [s.model_dump() for s in schemas]}


@app.get("/api/v2/audit")
def get_v2_audit_trail(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.ADMIN)),
):
    """Returns the in-memory prediction audit records from the track-aware inference engine. Requires ADMIN role."""
    engine = get_inference_engine()
    audits = engine.get_audit_records()
    return {"audit_records": [a.model_dump() for a in audits]}


@app.post("/api/v2/predict")
def unified_predict(
    req: UnifiedInferenceRequestSchema,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.OPERATOR)),
):
    """
    Unified track-aware inference endpoint.
    Routes prediction requests to dedicated adapters while strictly isolating datasets,
    tasks, and feature schemas.
    """
    # 1. Enforce research-mode gating for CWRU
    target_dataset = resolve_dataset_id(req.dataset_id)
    target_track = resolve_track_id(req.model_track_id) if req.model_track_id else None
    cwru_env_enabled = os.environ.get("ENABLE_CWRU_RESEARCH_INFERENCE", "false").lower() in ("true", "1")
    is_cwru_target = target_dataset == "cwru_bearing" or target_track == "cwru_bearing_fault"
    if is_cwru_target and not cwru_env_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "CWRU research inference is disabled by configuration (ENABLE_CWRU_RESEARCH_INFERENCE=false). "
                "Research benchmark models require explicit activation for local testing."
            ),
        )

    # 2. Execute track-aware inference
    try:
        engine = get_inference_engine()
        inference_req = InferenceRequest(
            dataset_id=req.dataset_id,
            task_id=req.task_id,
            model_id=req.model_id,
            model_version=req.model_version,
            feature_schema_id=req.feature_schema_id,
            features=req.records,
        )
        results = engine.predict(inference_req)

        predictions_data = [r.model_dump() for r in results]
        audits = engine.get_audit_records()
        latest_audit = audits[-1] if audits else None

        all_warnings: List[str] = []
        for r in results:
            all_warnings.extend(r.warnings)
        unique_warnings = list(dict.fromkeys(all_warnings))

        return {
            "status": "success",
            "dataset_id": req.dataset_id,
            "task_id": req.task_id,
            "model_id": results[0].model_id if results else req.model_id,
            "model_version": results[0].model_version if results else req.model_version,
            "sample_count": len(results),
            "probability_status": results[0].probability_status if results else "UNKNOWN",
            "predictions": predictions_data,
            "warnings": unique_warnings,
            "audit_id": latest_audit.request_id if latest_audit else None,
            "timestamp": latest_audit.timestamp if latest_audit else None,
        }
    except UnknownDatasetError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Dataset resolution error: {str(e)}")
    except DatasetUnavailableError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Dataset unavailable: {str(e)}")
    except UnknownModelError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Model resolution error: {str(e)}")
    except ModelUnavailableError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Model unavailable: {str(e)}")
    except UnknownSchemaError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Feature schema error: {str(e)}")
    except (IncompatibleTrackError, IncompatibleTaskError, CompatibilityError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Compatibility validation failure: {str(e)}")
    except (SchemaValidationError, MissingValueError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Input schema validation failure: {str(e)}")
    except ArtifactIntegrityError as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Model integrity failure: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Inference execution failure: {str(e)}")


# -------------------------------------------------------------
# Stage 4 Routers (Telemetry, Diagnostics, RUL, Auth)
# -------------------------------------------------------------
app.include_router(telemetry_router)
app.include_router(diagnostics_router)
app.include_router(rul_router)
app.include_router(auth_router)
app.include_router(observability_router)







