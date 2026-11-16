"""
Feature Schema Registry for Predictive Maintenance Intelligence System.
Maintains versioned feature contracts, strict feature whitelists, physical units,
and validation rules for incoming telemetry and vibration features.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from src.registry.exceptions import (
    MissingValueError,
    SchemaValidationError,
    UnknownSchemaError,
)
from src.schemas.registry_schemas import FeatureSchemaRecord, MissingValuePolicy


class FeatureSchemaRegistry:
    """
    Registry and validator for input feature contracts.
    Enforces exact feature names, order, types, and strict zero-imputation policy.
    """

    def __init__(self) -> None:
        self._schemas: Dict[str, FeatureSchemaRecord] = {}
        self._register_default_schemas()

    def register_schema(self, record: FeatureSchemaRecord) -> None:
        """Registers a feature schema record."""
        self._schemas[record.feature_schema_id] = record

    def get_schema(self, schema_id: str) -> FeatureSchemaRecord:
        """Retrieves a schema record by its identifier."""
        if schema_id not in self._schemas:
            raise UnknownSchemaError(
                f"Unknown feature schema identifier '{schema_id}'. "
                f"Registered schemas: {list(self._schemas.keys())}"
            )
        return self._schemas[schema_id]

    def list_schemas(self) -> List[FeatureSchemaRecord]:
        """Returns all registered feature schemas."""
        return list(self._schemas.values())

    def validate_features(
        self,
        schema_id: str,
        data: Union[pd.DataFrame, np.ndarray, Dict[str, Any], List[Dict[str, Any]]],
        allow_extra_columns: bool = False,
    ) -> Union[pd.DataFrame, np.ndarray]:
        """
        Validates input data against the specified feature schema contract.

        Parameters
        ----------
        schema_id : str
            Identifier of registered feature schema.
        data : DataFrame, ndarray, dict, or list of dicts
            Input feature data.
        allow_extra_columns : bool, default False
            If False, extra columns in DataFrame or dict are strictly rejected.
            If True, only required features are extracted in strict order.

        Returns
        -------
        Validated DataFrame or ndarray structured in exact schema order.
        """
        schema = self.get_schema(schema_id)

        # Convert dict or list of dicts to DataFrame
        if isinstance(data, dict):
            df = pd.DataFrame([data])
            return self._validate_dataframe(df, schema, allow_extra_columns=allow_extra_columns)
        elif isinstance(data, list):
            if not data or not isinstance(data[0], dict):
                raise SchemaValidationError("List input must contain dictionaries of feature values.")
            df = pd.DataFrame(data)
            return self._validate_dataframe(df, schema, allow_extra_columns=allow_extra_columns)
        elif isinstance(data, pd.DataFrame):
            return self._validate_dataframe(data.copy(), schema, allow_extra_columns=allow_extra_columns)
        elif isinstance(data, np.ndarray):
            return self._validate_ndarray(data, schema)
        else:
            raise SchemaValidationError(
                f"Unsupported input data type '{type(data).__name__}'. "
                "Expected pandas.DataFrame, numpy.ndarray, dict, or list of dicts."
            )

    def _validate_dataframe(
        self,
        df: pd.DataFrame,
        schema: FeatureSchemaRecord,
        allow_extra_columns: bool,
    ) -> pd.DataFrame:
        """Validates a DataFrame against a FeatureSchemaRecord."""
        if df is None or df.empty:
            raise SchemaValidationError(f"Input DataFrame is empty or None for schema '{schema.feature_schema_id}'.")

        # Check for missing required features
        missing = [f for f in schema.required_features if f not in df.columns]
        if missing:
            raise SchemaValidationError(
                f"Input DataFrame is missing required features for schema '{schema.feature_schema_id}': {missing}"
            )

        # Check for unauthorized extra columns
        if not allow_extra_columns:
            extra = [c for c in df.columns if c not in schema.feature_names]
            if extra:
                raise SchemaValidationError(
                    f"Input DataFrame contains unauthorized extra columns for schema '{schema.feature_schema_id}': {extra}. "
                    f"Strict schema allows only: {schema.feature_names}"
                )

        # Extract strictly ordered required features
        ordered_df = df[schema.feature_order].copy()

        # Check for NaN / null values under strict rejection policy
        null_counts = ordered_df.isnull().sum()
        if null_counts.sum() > 0:
            bad_cols = null_counts[null_counts > 0].to_dict()
            raise MissingValueError(
                f"Input DataFrame violates missing-value rejection policy for '{schema.feature_schema_id}'. "
                f"Found NaN/null values in columns: {bad_cols}"
            )

        # For numeric columns, verify finite values (no Inf or -Inf)
        for col in schema.feature_order:
            if schema.feature_types.get(col) in ["float64", "float32", "int64", "int32"]:
                try:
                    num_series = pd.to_numeric(ordered_df[col], errors="coerce")
                    if num_series.isnull().any():
                        raise MissingValueError(
                            f"Column '{col}' in schema '{schema.feature_schema_id}' contains non-numeric values."
                        )
                    if not np.all(np.isfinite(num_series.values)):
                        raise MissingValueError(
                            f"Column '{col}' in schema '{schema.feature_schema_id}' contains non-finite values (Inf/-Inf)."
                        )
                except Exception as e:
                    if isinstance(e, MissingValueError):
                        raise
                    raise SchemaValidationError(f"Type check failed for column '{col}': {e}")

        # Check feature domain boundaries if configured
        if schema.feature_bounds:
            for col in schema.feature_order:
                if col in schema.feature_bounds:
                    min_val, max_val = schema.feature_bounds[col]
                    col_series = ordered_df[col]
                    if min_val is not None and (col_series < min_val).any():
                        bad_val = float(col_series[col_series < min_val].iloc[0])
                        raise SchemaValidationError(
                            f"Feature '{col}' value {bad_val} is below minimum allowed {min_val} for schema '{schema.feature_schema_id}'."
                        )
                    if max_val is not None and (col_series > max_val).any():
                        bad_val = float(col_series[col_series > max_val].iloc[0])
                        raise SchemaValidationError(
                            f"Feature '{col}' value {bad_val} exceeds maximum allowed {max_val} for schema '{schema.feature_schema_id}'."
                        )

        return ordered_df

    def _validate_ndarray(
        self,
        arr: np.ndarray,
        schema: FeatureSchemaRecord,
    ) -> np.ndarray:
        """Validates a numpy ndarray against a FeatureSchemaRecord."""
        if arr is None or arr.size == 0:
            raise SchemaValidationError(f"Input ndarray is empty or None for schema '{schema.feature_schema_id}'.")

        # Convert to 2D
        if arr.ndim == 1:
            arr_2d = arr.reshape(1, -1)
        elif arr.ndim == 2:
            arr_2d = arr
        else:
            raise SchemaValidationError(
                f"Expected 1D or 2D array, got {arr.ndim}D array for schema '{schema.feature_schema_id}'."
            )

        expected_width = len(schema.feature_order)
        if arr_2d.shape[1] != expected_width:
            raise SchemaValidationError(
                f"Array feature dimension mismatch for schema '{schema.feature_schema_id}'. "
                f"Expected exactly {expected_width} columns matching feature order {schema.feature_order}, "
                f"but received array with {arr_2d.shape[1]} columns."
            )

        # Check for NaN / Inf
        if not np.all(np.isfinite(arr_2d)):
            nan_count = int(np.isnan(arr_2d).sum())
            inf_count = int(np.isinf(arr_2d).sum())
            raise MissingValueError(
                f"Input array contains non-finite values ({nan_count} NaNs, {inf_count} Infs). "
                f"Rejection policy strictly enforced for schema '{schema.feature_schema_id}'."
            )

        # Check feature domain boundaries if configured
        if schema.feature_bounds:
            for idx, col in enumerate(schema.feature_order):
                if col in schema.feature_bounds:
                    min_val, max_val = schema.feature_bounds[col]
                    col_vals = arr_2d[:, idx]
                    if min_val is not None and np.any(col_vals < min_val):
                        bad_val = float(col_vals[col_vals < min_val][0])
                        raise SchemaValidationError(
                            f"Feature '{col}' value {bad_val} is below minimum allowed {min_val} for schema '{schema.feature_schema_id}'."
                        )
                    if max_val is not None and np.any(col_vals > max_val):
                        bad_val = float(col_vals[col_vals > max_val][0])
                        raise SchemaValidationError(
                            f"Feature '{col}' value {bad_val} exceeds maximum allowed {max_val} for schema '{schema.feature_schema_id}'."
                        )

        return arr_2d.astype(np.float64)

    def _register_default_schemas(self) -> None:
        """Registers the canonical AI4I and CWRU feature schemas."""

        # 1. AI4I Tabular V1 Schema
        ai4i_features = [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ]
        ai4i_types = {
            "Type": "categorical (L, M, H)",
            "Air temperature [K]": "float64",
            "Process temperature [K]": "float64",
            "Rotational speed [rpm]": "float64",
            "Torque [Nm]": "float64",
            "Tool wear [min]": "float64",
        }
        ai4i_units = {
            "Type": "dimensionless_category",
            "Air temperature [K]": "K",
            "Process temperature [K]": "K",
            "Rotational speed [rpm]": "rpm",
            "Torque [Nm]": "Nm",
            "Tool wear [min]": "min",
        }

        self.register_schema(
            FeatureSchemaRecord(
                feature_schema_id="ai4i_tabular_v1",
                schema_version="1.0.0",
                dataset_id="ai4i_machine_failure",
                feature_names=ai4i_features,
                feature_order=ai4i_features,
                feature_types=ai4i_types,
                feature_units=ai4i_units,
                required_features=ai4i_features,
                missing_value_policy="REJECT (Null, NaN, or non-finite values rejected)",
                preprocessing_version="ai4i_pipeline_v1",
                description="Tabular telemetry input schema for AI4I 2020 predictive maintenance machine failure prediction.",
            )
        )

        # 2. CWRU Time-Frequency 16-Feature V1 Schema
        cwru_features = [
            "de_rms",
            "de_peak_to_peak",
            "de_kurtosis",
            "de_skewness",
            "de_crest_factor",
            "de_shape_factor",
            "de_impulse_factor",
            "de_margin_factor",
            "spectral_centroid",
            "spectral_spread",
            "resonance_band_magnitude_kurtosis",
            "bpfo_envelope_power",
            "bpfi_envelope_power",
            "two_bsf_envelope_power",
            "shaft_harmonics_ratio",
            "high_freq_resonance_ratio",
        ]
        cwru_types = {f: "float64" for f in cwru_features}
        cwru_units = {
            "de_rms": "g",
            "de_peak_to_peak": "g",
            "de_kurtosis": "dimensionless",
            "de_skewness": "dimensionless",
            "de_crest_factor": "dimensionless",
            "de_shape_factor": "dimensionless",
            "de_impulse_factor": "dimensionless",
            "de_margin_factor": "dimensionless",
            "spectral_centroid": "Hz",
            "spectral_spread": "Hz",
            "resonance_band_magnitude_kurtosis": "dimensionless",
            "bpfo_envelope_power": "raw_magnitude_squared_sum",
            "bpfi_envelope_power": "raw_magnitude_squared_sum",
            "two_bsf_envelope_power": "raw_magnitude_squared_sum",
            "shaft_harmonics_ratio": "dimensionless",
            "high_freq_resonance_ratio": "dimensionless",
        }
        cwru_bounds = {
            "spectral_centroid": (0.0, 5000.0),
            "spectral_spread": (0.0, 2500.0),
            "de_rms": (0.0, None),
            "de_peak_to_peak": (0.0, None),
            "de_kurtosis": (1.0, None),
            "de_crest_factor": (1.0, None),
            "de_shape_factor": (1.0, None),
            "de_impulse_factor": (1.0, None),
            "de_margin_factor": (1.0, None),
            "resonance_band_magnitude_kurtosis": (1.0, None),
            "bpfo_envelope_power": (0.0, None),
            "bpfi_envelope_power": (0.0, None),
            "two_bsf_envelope_power": (0.0, None),
            "shaft_harmonics_ratio": (0.0, 1.0),
            "high_freq_resonance_ratio": (0.0, 1.0),
        }

        self.register_schema(
            FeatureSchemaRecord(
                feature_schema_id="cwru_time_freq_16feat_v1",
                schema_version="1.0.0",
                dataset_id="cwru_bearing",
                feature_names=cwru_features,
                feature_order=cwru_features,
                feature_types=cwru_types,
                feature_units=cwru_units,
                required_features=cwru_features,
                missing_value_policy="REJECT (NaN or Inf values raise ValueError; no silent default filling)",
                preprocessing_version="cwru_cohort_harmonization_v1",
                description=(
                    "Approved 16-feature time-frequency and envelope power representation for "
                    "CWRU bearing fault diagnosis across drive-end accelerometer signals. "
                    "Frequency-domain integrations are strictly bounded to the [0, 5000] Hz passband "
                    "(fs=12 kHz, Nyquist=6 kHz; passband limited to 5 kHz by anti-aliasing cut-off), "
                    "mathematically bounding spectral_centroid strictly to [0.0, 5000.0] Hz."
                ),
                feature_bounds=cwru_bounds,
            )
        )

        # 3. Operational Telemetry Vibration 12-Feature Schema (Stage 4A)
        op_features = [
            "rms_g",
            "mean_abs_g",
            "peak_abs_g",
            "peak_to_peak_g",
            "skewness",
            "pearson_kurtosis",
            "crest_factor",
            "shape_factor",
            "impulse_factor",
            "dominant_frequency_hz",
            "spectral_centroid_hz",
            "spectral_spread_hz",
        ]
        op_types = {f: "float64" for f in op_features}
        op_units = {
            "rms_g": "g",
            "mean_abs_g": "g",
            "peak_abs_g": "g",
            "peak_to_peak_g": "g",
            "skewness": "dimensionless",
            "pearson_kurtosis": "dimensionless",
            "crest_factor": "dimensionless",
            "shape_factor": "dimensionless",
            "impulse_factor": "dimensionless",
            "dominant_frequency_hz": "Hz",
            "spectral_centroid_hz": "Hz",
            "spectral_spread_hz": "Hz",
        }
        op_bounds = {
            "rms_g": (0.0, None),
            "mean_abs_g": (0.0, None),
            "peak_abs_g": (0.0, None),
            "peak_to_peak_g": (0.0, None),
            "pearson_kurtosis": (1.0, None),
            "crest_factor": (1.0, None),
            "shape_factor": (1.0, None),
            "impulse_factor": (1.0, None),
            "dominant_frequency_hz": (0.0, None),
            "spectral_centroid_hz": (0.0, None),
            "spectral_spread_hz": (0.0, None),
        }
        self.register_schema(
            FeatureSchemaRecord(
                feature_schema_id="operational_vibration_features_v1",
                schema_version="1.0.0",
                dataset_id="operational_telemetry",
                feature_names=op_features,
                feature_order=op_features,
                feature_types=op_types,
                feature_units=op_units,
                required_features=op_features,
                missing_value_policy="REJECT (NaN or Inf values raise ValueError; no silent default filling)",
                preprocessing_version="operational_edge_windowing_v1",
                description=(
                    "Standardized 12-feature operational vibration representation for real-time machinery "
                    "telemetry streams. Distinct from CWRU research benchmark schema."
                ),
                feature_bounds=op_bounds,
            )
        )

        # 4. NASA IMS Bearing Degradation 6-Feature Schema (Stage 4C)
        deg_features = [
            "rms_progression_ratio",
            "peak_to_peak_growth",
            "kurtosis_trend",
            "crest_factor_trend",
            "high_freq_energy_ratio",
            "window_variation",
        ]
        deg_types = {f: "float64" for f in deg_features}
        deg_units = {
            "rms_progression_ratio": "dimensionless_ratio",
            "peak_to_peak_growth": "dimensionless_ratio",
            "kurtosis_trend": "gradient_per_hour",
            "crest_factor_trend": "gradient_per_hour",
            "high_freq_energy_ratio": "ratio",
            "window_variation": "g",
        }
        deg_bounds = {
            "rms_progression_ratio": (0.0, None),
            "peak_to_peak_growth": (0.0, None),
            "high_freq_energy_ratio": (0.0, 1.0),
            "window_variation": (0.0, None),
        }
        self.register_schema(
            FeatureSchemaRecord(
                feature_schema_id="bearing_degradation_features_v1",
                schema_version="1.0.0",
                dataset_id="nasa_ims_bearing",
                feature_names=deg_features,
                feature_order=deg_features,
                feature_types=deg_types,
                feature_units=deg_units,
                required_features=deg_features,
                missing_value_policy="REJECT (NaN or Inf values raise ValueError; no silent default filling)",
                preprocessing_version="bearing_disjoint_run_to_failure_v1",
                description=(
                    "Degradation trajectory feature representation tracking rolling bearing wear progression "
                    "relative to baseline operational conditions. Specifically designed for RUL regression."
                ),
                feature_bounds=deg_bounds,
            )
        )


# Singleton instance
_SCHEMA_REGISTRY_INSTANCE: Optional[FeatureSchemaRegistry] = None


def get_schema_registry() -> FeatureSchemaRegistry:
    """Returns the singleton instance of FeatureSchemaRegistry."""
    global _SCHEMA_REGISTRY_INSTANCE
    if _SCHEMA_REGISTRY_INSTANCE is None:
        _SCHEMA_REGISTRY_INSTANCE = FeatureSchemaRegistry()
    return _SCHEMA_REGISTRY_INSTANCE
