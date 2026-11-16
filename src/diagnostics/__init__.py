"""
Diagnostics and Explainability package (Stage 4B).
"""

from src.diagnostics.models import (
    AnomalyLevel,
    AlertStatus,
    AnomalyResult,
    AlertRecord,
    ModelExplanationResult,
    DiagnosticSummary,
)
from src.diagnostics.anomaly import AnomalyDetector
from src.diagnostics.alerts import AlertManager
from src.diagnostics.explainability import explain_ai4i_prediction, explain_cwru_prediction
from src.diagnostics.service import DiagnosticService, get_diagnostic_service
from src.diagnostics.router import diagnostics_router

__all__ = [
    "AnomalyLevel",
    "AlertStatus",
    "AnomalyResult",
    "AlertRecord",
    "ModelExplanationResult",
    "DiagnosticSummary",
    "AnomalyDetector",
    "AlertManager",
    "explain_ai4i_prediction",
    "explain_cwru_prediction",
    "DiagnosticService",
    "get_diagnostic_service",
    "diagnostics_router",
]
