/**
 * Typed API Client for the Predictive Maintenance Intelligence FastAPI Backend.
 */

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") || "http://localhost:8000";

export interface HealthResponse {
  status: string;
  model_ready: boolean;
  model_name: string;
  version: string;
}

export interface OverviewResponse {
  dataset_name: string;
  doi: string;
  license: string;
  total_observations: number;
  class_distribution: {
    normal_count: number;
    failure_count: number;
    failure_rate_pct: number;
  };
  quality_variants: {
    [key: string]: { count: number; pct: number };
  };
  sensor_specifications: {
    [key: string]: { min: number; max: number; default: number; unit?: string; options?: string[] };
  };
  selected_model: {
    model_name: string;
    decision_threshold: number;
    selection_criterion: string;
    feature_count: number;
    features: string[];
  };
  synthetic_benchmark_notice: string;
}

export interface MetricsResponse {
  dataset_split: {
    n_train: number;
    n_test: number;
    train_failures: number;
    test_failures: number;
    train_failure_rate_pct: number;
    test_failure_rate_pct: number;
  };
  metadata: {
    selected_model: string;
    selected_threshold: number;
    threshold_selection_method: string;
    training_sample_count: number;
    test_sample_count: number;
    features: string[];
  };
  out_of_fold_validation_results: {
    logistic_regression: {
      default_threshold_0_5: any;
      f2_optimal_threshold: any;
    };
    random_forest: {
      default_threshold_0_5: any;
      f2_optimal_threshold: any;
    };
  };
  held_out_test_results: {
    logistic_regression: {
      default_threshold_0_5: any;
      training_selected_threshold: any;
    };
    random_forest: {
      default_threshold_0_5: any;
      training_selected_threshold: any;
    };
  };
  feature_importance_rf: Record<string, number>;
  feature_coefficients_lr: Record<string, number>;
}

export interface StatisticsResponse {
  sample_size: number;
  alpha_threshold: number;
  multiple_testing_correction: string;
  numeric_tests: Array<{
    feature: string;
    n_non_failure: number;
    n_failure: number;
    median_non_failure: number;
    iqr_non_failure: number;
    median_failure: number;
    iqr_failure: number;
    median_difference: number;
    u_statistic: number;
    raw_p_value: number;
    fdr_adjusted_p_value: number;
    rank_biserial_r: number;
    is_significant_fdr: boolean;
  }>;
  categorical_test: {
    status: string;
    contingency_table: Record<string, Record<string, number>>;
    breakdown_by_type: Record<string, { total_count: number; failure_count: number; failure_rate_pct: number }>;
    chi2_statistic: number;
    degrees_of_freedom: number;
    p_value: number;
    is_significant: boolean;
    cramers_v: number;
    assumptions: {
      min_expected_frequency: number;
      pct_expected_under_5: number;
      assumptions_met: boolean;
    };
  };
  interpretations: {
    dataset_nature: string;
    causality_caveat: string;
    fdr_correction_summary: string;
    strongest_numeric_association: {
      feature: string;
      rank_biserial_r: number;
      median_failure: number;
      median_non_failure: number;
    };
    machine_type_association: {
      chi2_stat: number;
      p_value: number;
      cramers_v: number;
      is_significant: boolean;
      interpretation: string;
    };
  };
}

export interface PredictionResult {
  model_name: string;
  decision_threshold: number;
  estimated_anomaly_score: number;
  predicted_label: number;
  status: "NORMAL_OPERATION" | "ATTENTION_ADVISED" | "MAINTENANCE_REQUIRED";
  risk_level: "LOW" | "ELEVATED" | "HIGH";
  score_interpretation: string;
  safety_disclaimer: string;
}

export interface SensorReading {
  Type: "L" | "M" | "H";
  "Air temperature [K]": number;
  "Process temperature [K]": number;
  "Rotational speed [rpm]": number;
  "Torque [Nm]": number;
  "Tool wear [min]": number;
}

export interface SimulatorStepResult {
  next_state: any;
  reading: SensorReading;
  metadata: {
    tick: number;
    scenario: string;
    tool_cycle: number;
    tool_replaced: boolean;
    is_simulated: boolean;
    disclaimer: string;
  };
  prediction: PredictionResult;
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let errorDetail = `Request failed with status ${res.status}`;
    try {
      const errJson = await res.json();
      if (errJson.detail) errorDetail = errJson.detail;
    } catch {
      // Ignore json parse error
    }
    throw new Error(errorDetail);
  }
  return res.json() as Promise<T>;
}

export async function checkBackendHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, { cache: "no-store" });
  return handleResponse<HealthResponse>(res);
}

export async function fetchOverviewData(): Promise<OverviewResponse> {
  const res = await fetch(`${API_BASE_URL}/api/overview`, { cache: "no-store" });
  return handleResponse<OverviewResponse>(res);
}

export async function fetchModelMetrics(): Promise<MetricsResponse> {
  const res = await fetch(`${API_BASE_URL}/api/model/metrics`, { cache: "no-store" });
  return handleResponse<MetricsResponse>(res);
}

export async function fetchStatistics(): Promise<StatisticsResponse> {
  const res = await fetch(`${API_BASE_URL}/api/statistics`, { cache: "no-store" });
  return handleResponse<StatisticsResponse>(res);
}

export async function predictTelemetry(input: SensorReading): Promise<PredictionResult> {
  const res = await fetch(`${API_BASE_URL}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  return handleResponse<PredictionResult>(res);
}

export async function initializeSimulator(
  scenario: string = "normal",
  machineType: string = "L",
  seed: number = 42
): Promise<{ state: any; scenario: string; machine_type: string; is_simulated: boolean }> {
  const res = await fetch(`${API_BASE_URL}/api/simulator/initialize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario, machine_type: machineType, seed }),
  });
  return handleResponse(res);
}

export async function stepSimulator(state: any): Promise<SimulatorStepResult> {
  const res = await fetch(`${API_BASE_URL}/api/simulator/step`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ state }),
  });
  return handleResponse<SimulatorStepResult>(res);
}

// -------------------------------------------------------------
// V2 Multi-Dataset Platform Types & Functions (Stage 3D)
// -------------------------------------------------------------

export interface V2TrackInfo {
  dataset_id: string;
  model_track_id: string;
  name: string;
  status: "ACCEPTED_FOR_PRODUCTION" | "ACCEPTED_RESEARCH" | "EXPERIMENTAL" | "PLANNED_CANDIDATE";
  default_task_id: string;
  supported_tasks: string[];
  feature_schema_id: string;
  feature_count: number;
  research_only: boolean;
  research_inference_enabled?: boolean;
}

export interface V2ConfigResponse {
  service: string;
  version: string;
  research_gating: {
    cwru_research_enabled: boolean;
    status: string;
    notice: string;
  };
  supported_tracks: V2TrackInfo[];
}

export interface V2DatasetRecord {
  dataset_id: string;
  dataset_name: string;
  source: string;
  dataset_version: string;
  licence: string;
  commercial_usage_status: string;
  data_format: string;
  description: string;
  supported_task_ids: string[];
  associated_feature_schema_ids: string[];
  provenance: string;
  availability_status: string;
}

export interface V2ModelRecord {
  model_id: string;
  model_track_id: string;
  dataset_id: string;
  task_id: string;
  task_type: string;
  model_family: string;
  model_version: string;
  feature_schema_id: string;
  feature_schema_version: string;
  preprocessing_version: string;
  target_definition: string;
  class_mapping: (string | number)[];
  training_configuration: Record<string, any>;
  training_dataset_version: string;
  validation_protocols: string[];
  validation_metrics: Record<string, any>;
  calibration_status: string;
  artifact_location: string;
  artifact_checksum: string;
  acceptance_status: string;
  known_limitations: string[];
  created_at: string;
}

export interface V2SchemaRecord {
  feature_schema_id: string;
  schema_version: string;
  dataset_id: string;
  feature_names: string[];
  feature_order: string[];
  feature_types: Record<string, string>;
  feature_units: Record<string, string>;
  required_features: string[];
  missing_value_policy: string;
  preprocessing_version: string;
  description: string;
}

export interface V2PredictionRequest {
  dataset_id: string;
  task_id: string;
  model_track_id?: string;
  model_id?: string;
  model_version?: string;
  feature_schema_id?: string;
  feature_schema_version?: string;
  preprocessing_version?: string;
  records: Record<string, any> | Record<string, any>[] | number[][];
}

export interface V2PredictionItem {
  prediction_id: string;
  dataset_id: string;
  model_track_id: string;
  model_id: string;
  model_version: string;
  task_id: string;
  task_type: string;
  feature_schema_id: string;
  feature_schema_version: string;
  preprocessing_version: string;
  predicted_class: string | number;
  class_scores: Record<string, number>;
  probability_status: string;
  prediction_timestamp: string;
  warnings: string[];
  provenance: Record<string, any>;
  details: Record<string, any>;
}

export interface V2PredictionResponse {
  status: string;
  dataset_id: string;
  task_id: string;
  model_id: string;
  model_version: string;
  sample_count: number;
  probability_status: string;
  predictions: V2PredictionItem[];
  warnings: string[];
  audit_id?: string;
  timestamp?: string;
}

export interface V2AuditRecord {
  request_id: string;
  timestamp: string;
  dataset_id: string;
  model_id: string;
  model_version: string;
  feature_schema_id: string;
  sample_count: number;
  validation_status: string;
  warnings: string[];
  prediction_ids: string[];
}

export interface CWRU16Features {
  de_rms: number;
  de_peak_to_peak: number;
  de_kurtosis: number;
  de_skewness: number;
  de_crest_factor: number;
  de_shape_factor: number;
  de_impulse_factor: number;
  de_margin_factor: number;
  spectral_centroid: number;
  spectral_spread: number;
  resonance_band_magnitude_kurtosis: number;
  bpfo_envelope_power: number;
  bpfi_envelope_power: number;
  two_bsf_envelope_power: number;
  shaft_harmonics_ratio: number;
  high_freq_resonance_ratio: number;
}

export async function fetchV2PlatformConfig(): Promise<V2ConfigResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v2/config`, { cache: "no-store" });
  return handleResponse<V2ConfigResponse>(res);
}

export async function fetchV2Datasets(): Promise<{ datasets: V2DatasetRecord[] }> {
  const res = await fetch(`${API_BASE_URL}/api/v2/datasets`, { cache: "no-store" });
  return handleResponse<{ datasets: V2DatasetRecord[] }>(res);
}

export async function fetchV2Models(): Promise<{ models: V2ModelRecord[] }> {
  const res = await fetch(`${API_BASE_URL}/api/v2/models`, { cache: "no-store" });
  return handleResponse<{ models: V2ModelRecord[] }>(res);
}

export async function fetchV2Schemas(): Promise<{ schemas: V2SchemaRecord[] }> {
  const res = await fetch(`${API_BASE_URL}/api/v2/schemas`, { cache: "no-store" });
  return handleResponse<{ schemas: V2SchemaRecord[] }>(res);
}

export async function fetchV2AuditTrail(): Promise<{ audit_records: V2AuditRecord[] }> {
  const res = await fetch(`${API_BASE_URL}/api/v2/audit`, { cache: "no-store" });
  return handleResponse<{ audit_records: V2AuditRecord[] }>(res);
}

export async function predictV2(req: V2PredictionRequest): Promise<V2PredictionResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v2/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  return handleResponse<V2PredictionResponse>(res);
}

// -------------------------------------------------------------
// Stage 4: Telemetry, Diagnostics, RUL & Security API Contracts
// -------------------------------------------------------------

export interface TelemetryAsset {
  asset_id: string;
  asset_name: string;
  asset_type: string;
  location: string;
  operating_status: string;
  metadata: Record<string, any>;
  created_at: string;
}

export interface TelemetrySensor {
  sensor_id: string;
  asset_id: string;
  sensor_name: string;
  sensor_type: string;
  measurement_type: string;
  measurement_unit: string;
  nominal_sampling_rate_hz: number;
  enabled: boolean;
}

export interface OperationalFeatures {
  feature_id: string;
  asset_id: string;
  sensor_id: string;
  window_id: string;
  rms_g: number;
  mean_abs_g: number;
  peak_abs_g: number;
  peak_to_peak_g: number;
  skewness: number;
  pearson_kurtosis: number;
  crest_factor: number;
  shape_factor: number;
  impulse_factor: number;
  dominant_frequency_hz: number;
  spectral_centroid_hz: number;
  spectral_spread_hz: number;
  source_type: string;
  timestamp: string;
}

export interface AssetTelemetrySummary {
  asset_id: string;
  asset_name: string;
  operating_status: string;
  latest_feature: OperationalFeatures | null;
  latest_window: {
    window_id: string;
    sample_count: number;
    sample_rate_hz: number;
    samples_preview: number[];
  } | null;
  sensor_readings: Record<string, any>;
  data_quality: {
    total_quality_events: number;
    active_monitored_sensors: number;
    metrics: Record<string, number>;
  };
}

export interface DiagnosticSummary {
  asset_id: string;
  current_anomaly_level: string;
  latest_anomaly_score: number;
  top_anomaly_features: Array<{
    feature_name: string;
    current_value: number;
    baseline_median: number;
    z_score: number;
    direction: string;
  }>;
  active_alerts_count: number;
  active_alerts: Array<AlertRecord>;
  trend_rms_g: number;
  trend_crest_factor: number;
  operating_condition_summary: string;
  timestamp: string;
}

export interface AlertRecord {
  alert_id: string;
  asset_id: string;
  sensor_id?: string;
  severity: string;
  status: string;
  title: string;
  description: string;
  created_at: string;
  acknowledged_by?: string;
  resolution_notes?: string;
}

export interface ModelExplanation {
  model_id: string;
  model_track: string;
  target_class_or_output: string;
  base_value: number;
  feature_attributions: Array<{
    feature_name: string;
    attribution_value: number;
    effect: string;
    abs_impact: number;
  }>;
  summary: string;
  disclaimer: string;
}

export interface RULPredictionResult {
  prediction_id: string;
  asset_id: string;
  model_id: string;
  model_track_id: string;
  predicted_rul_hours: number;
  prediction_interval_hours: [number, number];
  unit: string;
  degradation_stage: "HEALTHY" | "STEADY_DEGRADATION" | "ACCELERATED_WEAR" | "CRITICAL_REPLACEMENT_DUE";
  health_index: number;
  uncertainty_status: string;
  data_quality_status: string;
  timestamp: string;
  warnings: string[];
}

export interface DegradationTrajectoryPoint {
  operating_hours: number;
  true_rul_hours?: number;
  predicted_rul_hours: number;
  prediction_interval_hours: [number, number];
  health_index: number;
  rms_progression_ratio: number;
  degradation_stage: string;
}

export interface AuthUser {
  user_id: string;
  username: string;
  email: string;
  role: "ADMIN" | "MAINTAINER" | "OPERATOR" | "VIEWER";
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
  expires_in_seconds: number;
  user: AuthUser;
}

// -------------------------------------------------------------
// API Service Methods
// -------------------------------------------------------------

export async function fetchTelemetryAssets(): Promise<TelemetryAsset[]> {
  const res = await fetch(`${API_BASE_URL}/api/v2/telemetry/assets`, { cache: "no-store" });
  return handleResponse<TelemetryAsset[]>(res);
}

export async function fetchAssetTelemetry(assetId: string): Promise<AssetTelemetrySummary> {
  const res = await fetch(`${API_BASE_URL}/api/v2/telemetry/assets/${encodeURIComponent(assetId)}/telemetry`, {
    cache: "no-store",
  });
  return handleResponse<AssetTelemetrySummary>(res);
}

export async function triggerTelemetrySimulation(condition?: string): Promise<any> {
  const query = condition ? `?condition=${encodeURIComponent(condition)}` : "";
  const res = await fetch(`${API_BASE_URL}/api/v2/telemetry/simulate${query}`, {
    method: "POST",
  });
  return handleResponse<any>(res);
}

export async function fetchTelemetryHealth(): Promise<any> {
  const res = await fetch(`${API_BASE_URL}/api/v2/telemetry/health`, { cache: "no-store" });
  return handleResponse<any>(res);
}

export async function fetchAssetDiagnosticSummary(assetId: string): Promise<DiagnosticSummary> {
  const res = await fetch(`${API_BASE_URL}/api/v2/diagnostics/assets/${encodeURIComponent(assetId)}/summary`, {
    cache: "no-store",
  });
  return handleResponse<DiagnosticSummary>(res);
}

export async function fetchConditionTrends(assetId: string, limit = 50): Promise<{ asset_id: string; trends: any[] }> {
  const res = await fetch(
    `${API_BASE_URL}/api/v2/diagnostics/assets/${encodeURIComponent(assetId)}/trends?limit=${limit}`,
    { cache: "no-store" }
  );
  return handleResponse<{ asset_id: string; trends: any[] }>(res);
}

export async function fetchAlerts(assetId?: string, statusFilter?: string): Promise<AlertRecord[]> {
  let url = `${API_BASE_URL}/api/v2/diagnostics/alerts?`;
  if (assetId) url += `asset_id=${encodeURIComponent(assetId)}&`;
  if (statusFilter) url += `status_filter=${encodeURIComponent(statusFilter)}&`;
  const res = await fetch(url, { cache: "no-store" });
  return handleResponse<AlertRecord[]>(res);
}

export async function acknowledgeAlert(alertId: string, acknowledgedBy = "Operator"): Promise<AlertRecord> {
  const res = await fetch(`${API_BASE_URL}/api/v2/diagnostics/alerts/${encodeURIComponent(alertId)}/acknowledge`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ acknowledged_by: acknowledgedBy }),
  });
  return handleResponse<AlertRecord>(res);
}

export async function resolveAlert(alertId: string, resolvedBy = "Maintainer", notes = ""): Promise<AlertRecord> {
  const res = await fetch(`${API_BASE_URL}/api/v2/diagnostics/alerts/${encodeURIComponent(alertId)}/resolve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resolved_by: resolvedBy, resolution_notes: notes }),
  });
  return handleResponse<AlertRecord>(res);
}

export async function explainAi4i(inputData: Record<string, any>): Promise<ModelExplanation> {
  const res = await fetch(`${API_BASE_URL}/api/v2/diagnostics/explain/ai4i`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(inputData),
  });
  return handleResponse<ModelExplanation>(res);
}

export async function explainCwru(
  featuresDict: CWRU16Features | Record<string, number>,
  modelId = "cwru_bearing_fault_4class_rf_v1"
): Promise<ModelExplanation> {
  const res = await fetch(
    `${API_BASE_URL}/api/v2/diagnostics/explain/cwru?model_id=${encodeURIComponent(modelId)}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(featuresDict),
    }
  );
  return handleResponse<ModelExplanation>(res);
}

export async function predictRUL(
  assetId: string,
  features?: Record<string, number>,
  bearingId = "B1"
): Promise<RULPredictionResult> {
  const res = await fetch(`${API_BASE_URL}/api/v2/rul/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ asset_id: assetId, bearing_id: bearingId, features }),
  });
  return handleResponse<RULPredictionResult>(res);
}

export async function fetchRULTrajectory(
  assetId: string,
  totalHours = 700,
  points = 40
): Promise<{ status: string; asset_id: string; total_operating_hours: number; trajectory: DegradationTrajectoryPoint[] }> {
  const res = await fetch(
    `${API_BASE_URL}/api/v2/rul/trajectory/${encodeURIComponent(assetId)}?total_hours=${totalHours}&points=${points}`,
    { cache: "no-store" }
  );
  return handleResponse<{ status: string; asset_id: string; total_operating_hours: number; trajectory: DegradationTrajectoryPoint[] }>(res);
}

export async function fetchRULBenchmarks(): Promise<any> {
  const res = await fetch(`${API_BASE_URL}/api/v2/rul/benchmarks`, { cache: "no-store" });
  return handleResponse<any>(res);
}

export async function loginUser(username: string, password: string): Promise<LoginResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v2/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  return handleResponse<LoginResponse>(res);
}

export async function fetchCurrentUser(token: string): Promise<any> {
  const res = await fetch(`${API_BASE_URL}/api/v2/auth/me`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  return handleResponse<any>(res);
}

export async function logoutUser(token: string): Promise<any> {
  const res = await fetch(`${API_BASE_URL}/api/v2/auth/logout`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
  });
  return handleResponse<any>(res);
}

