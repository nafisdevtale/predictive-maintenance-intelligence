"""
Inference adapters package for multi-dataset predictive maintenance.
Provides dedicated adapters for AI4I machine failure and CWRU bearing fault tracks.
"""

from src.inference.adapters.ai4i_adapter import AI4IInferenceAdapter
from src.inference.adapters.cwru_adapter import (
    CWRUFourClassAdapter,
    CWRUThreeClassAdapter,
)

__all__ = [
    "AI4IInferenceAdapter",
    "CWRUFourClassAdapter",
    "CWRUThreeClassAdapter",
]
