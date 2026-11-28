"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import {
  SensorReading,
  PredictionResult,
  predictTelemetry,
  OverviewResponse,
  predictV2,
  V2PredictionResponse,
  CWRU16Features,
  DiagnosticSummary,
  AlertRecord,
  ModelExplanation,
  fetchAssetDiagnosticSummary,
  acknowledgeAlert,
  resolveAlert,
  explainAi4i,
  explainCwru,
  formatApiError,
  isUnauthorizedError,
} from "@/lib/api";
import {
  Stethoscope,
  AlertTriangle,
  CheckCircle2,
  AlertCircle,
  HelpCircle,
  Wrench,
  Thermometer,
  Zap,
  Gauge,
  Layers,
  ArrowRight,
  ClipboardList,
  Activity,
  ShieldAlert,
  Info,
  Sliders,
  RotateCcw,
} from "lucide-react";

interface DiagnosticsViewProps {
  overview: OverviewResponse | null;
  activeTrack?: "ai4i" | "cwru" | "live" | "operational";
  activeTask?: string;
  onTrackChange?: (track: "ai4i" | "cwru" | "live" | "operational") => void;
  onTaskChange?: (task: string) => void;
  cwruResearchEnabled?: boolean;
}

export function DiagnosticsView({
  overview,
  activeTrack = "ai4i",
  activeTask,
  onTrackChange,
  onTaskChange,
  cwruResearchEnabled = false,
}: DiagnosticsViewProps) {
  const { isAuthenticated, hasRole, handleApiError } = useAuth();
  const canOperate = hasRole("OPERATOR");
  const canMaintain = hasRole("MAINTAINER");
  // -------------------------------------------------------------
  // AI4I State
  // -------------------------------------------------------------
  const [type, setType] = useState<"L" | "M" | "H">("L");
  const [airTemp, setAirTemp] = useState<number>(298.1);
  const [procTemp, setProcTemp] = useState<number>(308.6);
  const [speed, setSpeed] = useState<number>(1551);
  const [torque, setTorque] = useState<number>(42.8);
  const [toolWear, setToolWear] = useState<number>(0);

  const [ai4iLoading, setAi4iLoading] = useState<boolean>(false);
  const [ai4iError, setAi4iError] = useState<string | null>(null);
  const [ai4iPrediction, setAi4iPrediction] = useState<PredictionResult | null>(null);
  const [ai4iExplanation, setAi4iExplanation] = useState<ModelExplanation | null>(null);
  const [explainLoading, setExplainLoading] = useState<boolean>(false);
  const [explainError, setExplainError] = useState<string | null>(null);

  // Operational Anomaly & Alert Management State (Stage 4B)
  const [diagSummary, setDiagSummary] = useState<DiagnosticSummary | null>(null);
  const [diagLoading, setDiagLoading] = useState<boolean>(false);
  const [diagError, setDiagError] = useState<string | null>(null);
  const [alertActionLoadingId, setAlertActionLoadingId] = useState<string | null>(null);
  const [alertError, setAlertError] = useState<string | null>(null);
  const [cwruExplanation, setCwruExplanation] = useState<ModelExplanation | null>(null);
  const [cwruExplainLoading, setCwruExplainLoading] = useState<boolean>(false);
  const [cwruExplainError, setCwruExplainError] = useState<string | null>(null);

  // -------------------------------------------------------------
  // CWRU State & Provenance Presets (from accepted cwru_features_v1.csv)
  // -------------------------------------------------------------
  const [cwruTask, setCwruTask] = useState<"cwru_bearing_fault_4class" | "cwru_bearing_fault_3class">(
    (activeTask as any) === "cwru_bearing_fault_3class"
      ? "cwru_bearing_fault_3class"
      : "cwru_bearing_fault_4class"
  );

  const CWRU_BENCHMARK_PRESETS: Record<
    "normal" | "inner_race" | "ball" | "outer_race",
    {
      name: string;
      provenance: {
        dataset_id: string;
        recording_id: number;
        window_index: number;
        ground_truth_class: string;
        defect_diameter: string;
        motor_load_hp: number;
        nominal_rpm: number;
        feature_schema_version: string;
      };
      features: CWRU16Features;
    }
  > = {
    normal: {
      name: "Normal Baseline (Rec 97, Win 0, 0 HP, 1797 RPM)",
      provenance: {
        dataset_id: "cwru_bearing",
        recording_id: 97,
        window_index: 0,
        ground_truth_class: "Normal",
        defect_diameter: "None (Healthy)",
        motor_load_hp: 0,
        nominal_rpm: 1797,
        feature_schema_version: "cwru_time_freq_16feat_v1",
      },
      features: {
        de_rms: 0.071253,
        de_peak_to_peak: 0.488015,
        de_kurtosis: 2.868389,
        de_skewness: -0.039327,
        de_crest_factor: 3.520069,
        de_shape_factor: 1.251771,
        de_impulse_factor: 4.406318,
        de_margin_factor: 5.212434,
        spectral_centroid: 3047.08,
        spectral_spread: 1633.81,
        resonance_band_magnitude_kurtosis: 191.47,
        bpfo_envelope_power: 76.13,
        bpfi_envelope_power: 13.08,
        two_bsf_envelope_power: 13.06,
        shaft_harmonics_ratio: 0.000062,
        high_freq_resonance_ratio: 0.698299,
      },
    },
    inner_race: {
      name: "Inner Race Fault (Rec 105, Win 0, 0 HP, 0.007\")",
      provenance: {
        dataset_id: "cwru_bearing",
        recording_id: 105,
        window_index: 0,
        ground_truth_class: "Inner Race",
        defect_diameter: "0.007 inches",
        motor_load_hp: 0,
        nominal_rpm: 1797,
        feature_schema_version: "cwru_time_freq_16feat_v1",
      },
      features: {
        de_rms: 0.286967,
        de_peak_to_peak: 2.667410,
        de_kurtosis: 5.466388,
        de_skewness: 0.145045,
        de_crest_factor: 5.179632,
        de_shape_factor: 1.400518,
        de_impulse_factor: 7.254166,
        de_margin_factor: 9.101931,
        spectral_centroid: 2696.71,
        spectral_spread: 942.42,
        resonance_band_magnitude_kurtosis: 33.99,
        bpfo_envelope_power: 2736.06,
        bpfi_envelope_power: 138628.14,
        two_bsf_envelope_power: 591.02,
        shaft_harmonics_ratio: 0.000025,
        high_freq_resonance_ratio: 0.710634,
      },
    },
    ball: {
      name: "Ball Fault (Rec 118, Win 0, 0 HP, 0.007\")",
      provenance: {
        dataset_id: "cwru_bearing",
        recording_id: 118,
        window_index: 0,
        ground_truth_class: "Ball",
        defect_diameter: "0.007 inches",
        motor_load_hp: 0,
        nominal_rpm: 1797,
        feature_schema_version: "cwru_time_freq_16feat_v1",
      },
      features: {
        de_rms: 0.135568,
        de_peak_to_peak: 1.003275,
        de_kurtosis: 3.050122,
        de_skewness: 0.001297,
        de_crest_factor: 3.752153,
        de_shape_factor: 1.252183,
        de_impulse_factor: 4.698383,
        de_margin_factor: 5.525122,
        spectral_centroid: 2880.98,
        spectral_spread: 901.65,
        resonance_band_magnitude_kurtosis: 12.88,
        bpfo_envelope_power: 242.74,
        bpfi_envelope_power: 1172.03,
        two_bsf_envelope_power: 1932.93,
        shaft_harmonics_ratio: 0.000024,
        high_freq_resonance_ratio: 0.865474,
      },
    },
    outer_race: {
      name: "Outer Race Fault (Rec 130, Win 0, 0 HP, 0.007\")",
      provenance: {
        dataset_id: "cwru_bearing",
        recording_id: 130,
        window_index: 0,
        ground_truth_class: "Outer Race",
        defect_diameter: "0.007 inches",
        motor_load_hp: 0,
        nominal_rpm: 1797,
        feature_schema_version: "cwru_time_freq_16feat_v1",
      },
      features: {
        de_rms: 0.683522,
        de_peak_to_peak: 6.626028,
        de_kurtosis: 7.643450,
        de_skewness: 0.092914,
        de_crest_factor: 5.196280,
        de_shape_factor: 1.645528,
        de_impulse_factor: 8.550621,
        de_margin_factor: 12.032447,
        spectral_centroid: 3226.84,
        spectral_spread: 455.97,
        resonance_band_magnitude_kurtosis: 41.17,
        bpfo_envelope_power: 1832415.43,
        bpfi_envelope_power: 395.97,
        two_bsf_envelope_power: 42503.61,
        shaft_harmonics_ratio: 0.000003,
        high_freq_resonance_ratio: 0.981357,
      },
    },
  };

  const [activeCWRUPreset, setActiveCWRUPreset] = useState<"normal" | "inner_race" | "ball" | "outer_race" | null>("normal");
  const [cwruFeatures, setCwruFeatures] = useState<CWRU16Features>(CWRU_BENCHMARK_PRESETS.normal.features);
  const [cwruLoading, setCwruLoading] = useState<boolean>(false);
  const [cwruError, setCwruError] = useState<string | null>(null);
  const [cwruPrediction, setCwruPrediction] = useState<V2PredictionResponse | null>(null);

  // -------------------------------------------------------------
  // AI4I Handlers
  // -------------------------------------------------------------
  const handleAI4IPreset = (presetName: string) => {
    switch (presetName) {
      case "normal":
        setType("L");
        setAirTemp(298.1);
        setProcTemp(308.6);
        setSpeed(1551);
        setTorque(42.8);
        setToolWear(10);
        break;
      case "thermal":
        setType("L");
        setAirTemp(303.5);
        setProcTemp(309.2);
        setSpeed(1320);
        setTorque(55.0);
        setToolWear(45);
        break;
      case "power":
        setType("M");
        setAirTemp(298.5);
        setProcTemp(308.8);
        setSpeed(2650);
        setTorque(68.5);
        setToolWear(60);
        break;
      case "wear":
        setType("H");
        setAirTemp(298.0);
        setProcTemp(308.5);
        setSpeed(1450);
        setTorque(50.0);
        setToolWear(235);
        break;
    }
  };

  const handleAI4IPredict = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!isAuthenticated || !canOperate || ai4iLoading) return;

    if (procTemp < airTemp) {
      setAi4iError(
        "Physical validation failure: Process temperature [K] must be greater than or equal to Air temperature [K]."
      );
      return;
    }

    setAi4iLoading(true);
    setAi4iError(null);
    setExplainError(null);

    const inputData: SensorReading = {
      Type: type,
      "Air temperature [K]": Number(airTemp),
      "Process temperature [K]": Number(procTemp),
      "Rotational speed [rpm]": Number(speed),
      "Torque [Nm]": Number(torque),
      "Tool wear [min]": Number(toolWear),
    };

    try {
      const res = await predictTelemetry(inputData);
      setAi4iPrediction(res);
    } catch (err: unknown) {
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setAi4iPrediction(null);
        setAi4iExplanation(null);
        return;
      }
      setAi4iError(formatApiError(err, "Failed to execute diagnostic prediction"));
    } finally {
      setAi4iLoading(false);
    }
  };

  // AI4I Physics checks
  const deltaT = Number((procTemp - airTemp).toFixed(2));
  const powerW = Math.round(torque * (speed * ((2 * Math.PI) / 60)));
  const overstrainProduct = Math.round(toolWear * torque);

  const isHDFRisk = deltaT < 8.6 && speed < 1380;
  const isPWFRisk = powerW < 3500 || powerW > 9000;
  const isOSFRisk =
    (type === "L" && overstrainProduct > 11000) ||
    (type === "M" && overstrainProduct > 12000) ||
    (type === "H" && overstrainProduct > 13000);
  const isTWFRisk = toolWear >= 200;

  // -------------------------------------------------------------
  // CWRU Handlers
  // -------------------------------------------------------------
  const handleCWRUPreset = (preset: "normal" | "inner_race" | "ball" | "outer_race") => {
    setActiveCWRUPreset(preset);
    setCwruFeatures(CWRU_BENCHMARK_PRESETS[preset].features);
  };

  const handleCWRUPredict = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!isAuthenticated || !canOperate || !cwruResearchEnabled || cwruLoading) return;
    setCwruLoading(true);
    setCwruError(null);
    setCwruExplainError(null);

    try {
      const res = await predictV2({
        dataset_id: "cwru_bearing",
        task_id: cwruTask,
        feature_schema_id: "cwru_time_freq_16feat_v1",
        records: cwruFeatures,
      });
      setCwruPrediction(res);
    } catch (err: unknown) {
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setCwruPrediction(null);
        setCwruExplanation(null);
        return;
      }
      setCwruError(formatApiError(err, "Failed to execute CWRU diagnostic inference"));
    } finally {
      setCwruLoading(false);
    }
  };

  const handleCWRUFeatureChange = (key: keyof CWRU16Features, val: string) => {
    setActiveCWRUPreset(null);
    const num = parseFloat(val);
    setCwruFeatures((prev) => ({
      ...prev,
      [key]: isNaN(num) ? 0 : num,
    }));
  };

  const loadDiagSummary = useCallback(async () => {
    if (!isAuthenticated) return;
    try {
      setDiagLoading(true);
      setDiagError(null);
      const data = await fetchAssetDiagnosticSummary("PUMP-01");
      setDiagSummary(data);
    } catch (err: unknown) {
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setDiagSummary(null);
        return;
      }
      setDiagError(formatApiError(err, "Unable to load operational diagnostic summary."));
    } finally {
      setDiagLoading(false);
    }
  }, [handleApiError, isAuthenticated]);

  useEffect(() => {
    if (!isAuthenticated) {
      setAi4iPrediction(null);
      setAi4iExplanation(null);
      setAi4iError(null);
      setExplainError(null);
      setCwruPrediction(null);
      setCwruExplanation(null);
      setCwruError(null);
      setCwruExplainError(null);
      setDiagSummary(null);
      setDiagError(null);
      setAlertError(null);
      return;
    }
    if (activeTrack === "operational") {
      void loadDiagSummary();
    }
  }, [activeTrack, isAuthenticated, loadDiagSummary]);

  const handleAcknowledgeAlert = async (alertId: string) => {
    if (!isAuthenticated || !canOperate || alertActionLoadingId) return;
    try {
      setAlertActionLoadingId(alertId);
      setAlertError(null);
      await acknowledgeAlert(alertId, "Plant Operator");
      await loadDiagSummary();
    } catch (err: unknown) {
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setDiagSummary(null);
        return;
      }
      setAlertError(formatApiError(err, "Failed to acknowledge alert."));
    } finally {
      setAlertActionLoadingId(null);
    }
  };

  const handleResolveAlert = async (alertId: string) => {
    if (!isAuthenticated || !canMaintain || alertActionLoadingId) return;
    try {
      setAlertActionLoadingId(alertId);
      setAlertError(null);
      await resolveAlert(alertId, "Maintenance Lead", "Inspected coupling and cleared defect");
      await loadDiagSummary();
    } catch (err: unknown) {
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setDiagSummary(null);
        return;
      }
      setAlertError(formatApiError(err, "Failed to resolve alert."));
    } finally {
      setAlertActionLoadingId(null);
    }
  };

  const handleExplainAI4I = async () => {
    if (!isAuthenticated || !canOperate || explainLoading) return;
    try {
      setExplainLoading(true);
      setExplainError(null);
      const exp = await explainAi4i({
        Type: type,
        "Air temperature [K]": airTemp,
        "Process temperature [K]": procTemp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": toolWear,
      });
      setAi4iExplanation(exp);
    } catch (err: unknown) {
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setAi4iExplanation(null);
        return;
      }
      setExplainError(formatApiError(err, "Failed to compute AI4I feature attribution."));
    } finally {
      setExplainLoading(false);
    }
  };

  const handleExplainCWRU = async () => {
    if (!isAuthenticated || !canOperate || !cwruResearchEnabled || cwruExplainLoading) return;
    try {
      setCwruExplainLoading(true);
      setCwruExplainError(null);
      const exp = await explainCwru(
        cwruFeatures,
        cwruTask === "cwru_bearing_fault_3class"
          ? "cwru_bearing_fault_3class_rf_v1"
          : "cwru_bearing_fault_4class_rf_v1"
      );
      setCwruExplanation(exp);
    } catch (err: unknown) {
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setCwruExplanation(null);
        return;
      }
      setCwruExplainError(formatApiError(err, "Failed to compute CWRU feature attribution."));
    } finally {
      setCwruExplainLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header with Track Selector */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Stethoscope className="w-5 h-5 text-indigo-600" />
            <h2 className="text-base font-bold text-slate-900">Diagnostic Intelligence Engine</h2>
            {activeTrack === "cwru" && (
              <span className="text-[10px] font-semibold uppercase bg-amber-100 text-amber-800 px-2 py-0.5 rounded border border-amber-200">
                Research Benchmark Mode
              </span>
            )}
          </div>
          <p className="text-xs text-slate-500 mt-1 max-w-3xl leading-relaxed">
            {activeTrack === "ai4i"
              ? "Evaluate milling machine telemetry against the production Random Forest pipeline and deterministic thermodynamic/mechanical failure criteria."
              : "Evaluate rolling bearing vibration feature vectors against the accepted CWRU research benchmark models (Four-Class Health State or Three-Class Fault Mode)."}
          </p>
        </div>

        {/* Global Track Toggle */}
        <div className="flex items-center bg-slate-100 p-1 rounded-lg border border-slate-200 text-xs">
          <button
            type="button"
            onClick={() => {
              if (onTrackChange) onTrackChange("ai4i");
            }}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTrack === "ai4i"
                ? "bg-white text-indigo-700 shadow-xs font-semibold"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            AI4I Milling Track
          </button>
          <button
            type="button"
            onClick={() => {
              if (onTrackChange) onTrackChange("cwru");
            }}
            className={`px-3 py-1.5 rounded-md font-medium transition flex items-center gap-1.5 ${
              activeTrack === "cwru"
                ? "bg-white text-amber-700 shadow-xs font-semibold"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <span>CWRU Bearing Track</span>
            <span className="text-[9px] bg-amber-200 text-amber-800 px-1 py-0.2 rounded font-mono">
              Research
            </span>
          </button>
          <button
            type="button"
            onClick={() => {
              if (onTrackChange) onTrackChange("operational");
            }}
            className={`px-3 py-1.5 rounded-md font-medium transition flex items-center gap-1.5 ${
              activeTrack === "operational"
                ? "bg-white text-rose-700 shadow-xs font-semibold"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <span>Live Anomaly & Alerts</span>
          </button>
        </div>
      </div>

      {/* =====================================================================
          AI4I MACHINE FAILURE DIAGNOSTICS SECTION
      ===================================================================== */}
      {activeTrack === "ai4i" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Input Parameters Form (5 columns) */}
          <div className="lg:col-span-5 bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <h3 className="text-sm font-semibold text-slate-900">AI4I Telemetry Configuration</h3>
              <span className="text-[10px] font-mono text-slate-500">6 Predictor Features</span>
            </div>

            {/* Quick Presets */}
            <div>
              <label className="block text-[11px] font-semibold text-slate-600 uppercase mb-1.5">
                Quick Test Presets
              </label>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => handleAI4IPreset("normal")}
                  className="px-2.5 py-1.5 text-xs bg-slate-50 hover:bg-slate-100 border border-slate-200 text-slate-700 rounded-lg text-left transition"
                >
                  Nominal Baseline
                </button>
                <button
                  type="button"
                  onClick={() => handleAI4IPreset("thermal")}
                  className="px-2.5 py-1.5 text-xs bg-amber-50 hover:bg-amber-100 border border-amber-200 text-amber-800 rounded-lg text-left transition"
                >
                  Thermal Stress (&Delta;T &lt; 8.6K)
                </button>
                <button
                  type="button"
                  onClick={() => handleAI4IPreset("power")}
                  className="px-2.5 py-1.5 text-xs bg-rose-50 hover:bg-rose-100 border border-rose-200 text-rose-800 rounded-lg text-left transition"
                >
                  Power / Load (P &gt; 9kW)
                </button>
                <button
                  type="button"
                  onClick={() => handleAI4IPreset("wear")}
                  className="px-2.5 py-1.5 text-xs bg-purple-50 hover:bg-purple-100 border border-purple-200 text-purple-800 rounded-lg text-left transition"
                >
                  Tool Wear (Wear &ge; 200m)
                </button>
              </div>
            </div>

            <form onSubmit={handleAI4IPredict} className="space-y-3 pt-2">
              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Equipment Class (Type)
                </label>
                <select
                  value={type}
                  onChange={(e) => setType(e.target.value as "L" | "M" | "H")}
                  className="w-full text-xs border border-slate-300 rounded-lg px-3 py-2 bg-slate-50 focus:ring-1 focus:ring-indigo-500"
                >
                  <option value="L">Type L (Standard Quality - 60% Fleet)</option>
                  <option value="M">Type M (Medium Quality - 30% Fleet)</option>
                  <option value="H">Type H (High Quality - 10% Fleet)</option>
                </select>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Air Temp [K]
                  </label>
                  <input
                    type="number"
                    step="0.1"
                    min="250"
                    max="350"
                    value={airTemp}
                    onChange={(e) => setAirTemp(parseFloat(e.target.value) || 0)}
                    className="w-full text-xs border border-slate-300 rounded-lg px-3 py-1.5 bg-slate-50 focus:ring-1 focus:ring-indigo-500 font-mono"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Process Temp [K]
                  </label>
                  <input
                    type="number"
                    step="0.1"
                    min="250"
                    max="350"
                    value={procTemp}
                    onChange={(e) => setProcTemp(parseFloat(e.target.value) || 0)}
                    className="w-full text-xs border border-slate-300 rounded-lg px-3 py-1.5 bg-slate-50 focus:ring-1 focus:ring-indigo-500 font-mono"
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Rotational Speed [rpm]
                </label>
                <input
                  type="number"
                  step="1"
                  min="500"
                  max="4000"
                  value={speed}
                  onChange={(e) => setSpeed(parseInt(e.target.value, 10) || 0)}
                  className="w-full text-xs border border-slate-300 rounded-lg px-3 py-1.5 bg-slate-50 focus:ring-1 focus:ring-indigo-500 font-mono"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Torque [Nm]
                </label>
                <input
                  type="number"
                  step="0.1"
                  min="0"
                  max="150"
                  value={torque}
                  onChange={(e) => setTorque(parseFloat(e.target.value) || 0)}
                  className="w-full text-xs border border-slate-300 rounded-lg px-3 py-1.5 bg-slate-50 focus:ring-1 focus:ring-indigo-500 font-mono"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Tool Wear [min]
                </label>
                <input
                  type="number"
                  step="1"
                  min="0"
                  max="500"
                  value={toolWear}
                  onChange={(e) => setToolWear(parseInt(e.target.value, 10) || 0)}
                  className="w-full text-xs border border-slate-300 rounded-lg px-3 py-1.5 bg-slate-50 focus:ring-1 focus:ring-indigo-500 font-mono"
                />
              </div>

              {ai4iError && (
                <div className="p-3 bg-rose-50 border border-rose-200 text-rose-700 rounded-lg text-xs flex items-start gap-2" role="alert">
                  <AlertCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />
                  <span>{ai4iError}</span>
                </div>
              )}

              {!canOperate && (
                <p className="text-[11px] text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5" data-testid="ai4i-role-notice">
                  Executing live AI4I diagnostic predictions requires OPERATOR role or higher.
                </p>
              )}

              <button
                type="submit"
                disabled={ai4iLoading || !canOperate}
                title={!canOperate ? "Requires OPERATOR role or higher" : "Execute AI4I diagnostic assessment"}
                className="w-full py-2 bg-indigo-600 hover:bg-indigo-700 text-white rounded-lg text-xs font-semibold transition flex items-center justify-center gap-2 shadow-xs disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {ai4iLoading ? "Computing Model Prediction..." : "Execute AI4I Diagnostic Assessment"}
              </button>
            </form>
          </div>

          {/* Results Column (7 columns) */}
          <div className="lg:col-span-7 space-y-4">
            {ai4iPrediction ? (
              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
                <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                  <span className="text-xs font-semibold text-slate-500 uppercase">Assessment Output</span>
                  <span className="text-[10px] font-mono text-slate-400">
                    Model: {ai4iPrediction.model_name}
                  </span>
                </div>

                {/* Status Hero */}
                <div
                  className={`p-4 rounded-xl border flex items-center justify-between ${
                    ai4iPrediction.status === "MAINTENANCE_REQUIRED"
                      ? "bg-rose-50 border-rose-200 text-rose-900"
                      : ai4iPrediction.status === "ATTENTION_ADVISED"
                      ? "bg-amber-50 border-amber-200 text-amber-900"
                      : "bg-emerald-50 border-emerald-200 text-emerald-900"
                  }`}
                >
                  <div className="flex items-center gap-3">
                    {ai4iPrediction.status === "MAINTENANCE_REQUIRED" ? (
                      <AlertTriangle className="w-8 h-8 text-rose-600" />
                    ) : ai4iPrediction.status === "ATTENTION_ADVISED" ? (
                      <AlertCircle className="w-8 h-8 text-amber-600" />
                    ) : (
                      <CheckCircle2 className="w-8 h-8 text-emerald-600" />
                    )}
                    <div>
                      <h4 className="text-sm font-bold uppercase tracking-wider">
                        {ai4iPrediction.status.replace("_", " ")}
                      </h4>
                      <p className="text-xs mt-0.5 opacity-80">
                        Risk Level: <span className="font-semibold">{ai4iPrediction.risk_level}</span>
                      </p>
                    </div>
                  </div>
                  <div className="text-right">
                    <span className="text-2xl font-mono font-bold">
                      {(ai4iPrediction.estimated_anomaly_score * 100).toFixed(1)}%
                    </span>
                    <p className="text-[10px] text-slate-500 font-mono">Anomaly Score</p>
                  </div>
                </div>

                {/* Score Interpretation */}
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-600 leading-relaxed">
                  <p className="font-medium text-slate-800 mb-1">Score Interpretation:</p>
                  {ai4iPrediction.score_interpretation}
                </div>

                {/* Physical Boundary Rules */}
                <div className="border border-slate-200 rounded-lg p-3 bg-slate-50 text-xs space-y-2">
                  <span className="font-semibold text-slate-700">Mechanical Failure Criterion Checks:</span>
                  <div className="grid grid-cols-2 gap-2 pt-1 font-mono text-[11px]">
                    <div className={`p-2 rounded border ${isHDFRisk ? "bg-amber-100 text-amber-900 border-amber-300" : "bg-white border-slate-200 text-slate-600"}`}>
                      &Delta;T &lt; 8.6K (Heat Dissipation): {isHDFRisk ? "TRIGGERED" : "NOMINAL"}
                    </div>
                    <div className={`p-2 rounded border ${isPWFRisk ? "bg-rose-100 text-rose-900 border-rose-300" : "bg-white border-slate-200 text-slate-600"}`}>
                      Power Envelope (3.5-9kW): {isPWFRisk ? "VIOLATED" : "NOMINAL"}
                    </div>
                    <div className={`p-2 rounded border ${isOSFRisk ? "bg-rose-100 text-rose-900 border-rose-300" : "bg-white border-slate-200 text-slate-600"}`}>
                      Overstrain Limit: {isOSFRisk ? "EXCEEDED" : "NOMINAL"}
                    </div>
                    <div className={`p-2 rounded border ${isTWFRisk ? "bg-purple-100 text-purple-900 border-purple-300" : "bg-white border-slate-200 text-slate-600"}`}>
                      Tool Wear Limit (200m): {isTWFRisk ? "EXCEEDED" : "NOMINAL"}
                    </div>
                  </div>
                </div>

                {/* Explainability Section */}
                <div className="pt-2 border-t border-slate-100 space-y-2">
                  <button
                    type="button"
                    onClick={() => void handleExplainAI4I()}
                    disabled={explainLoading || !canOperate}
                    title={!canOperate ? "Requires OPERATOR role or higher" : "Explain AI4I prediction"}
                    className="w-full py-2 bg-indigo-50 hover:bg-indigo-100 text-indigo-700 font-semibold rounded-lg text-xs flex items-center justify-center gap-1.5 transition border border-indigo-200 disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    <Sliders className="w-3.5 h-3.5" />
                    <span>{explainLoading ? "Computing Exact Path Attributions..." : "Explain Prediction (Saabas Tree-Path Decomposition)"}</span>
                  </button>

                  {explainError && (
                    <div className="p-2.5 bg-rose-50 border border-rose-200 text-rose-700 rounded-lg text-xs flex items-start gap-2" role="alert">
                      <AlertCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />
                      <span>{explainError}</span>
                    </div>
                  )}

                  {ai4iExplanation && (
                    <div className="mt-3 p-3 bg-slate-50 border border-slate-200 rounded-lg space-y-2">
                      <div className="flex items-center justify-between text-xs font-semibold text-slate-800">
                        <span>Feature Risk Attributions (Δp):</span>
                        <span className="font-mono text-[10px] text-slate-500">Base Probability: {(ai4iExplanation.base_value * 100).toFixed(1)}%</span>
                      </div>
                      <div className="space-y-1.5">
                        {ai4iExplanation.feature_attributions.map((attr) => (
                          <div key={attr.feature_name} className="flex items-center justify-between text-xs font-mono">
                            <span className="text-slate-600 truncate max-w-[200px]">{attr.feature_name}:</span>
                            <span className={`font-semibold ${attr.attribution_value > 0 ? "text-rose-600" : "text-emerald-600"}`}>
                              {attr.attribution_value > 0 ? `+${(attr.attribution_value * 100).toFixed(2)}%` : `${(attr.attribution_value * 100).toFixed(2)}%`}
                            </span>
                          </div>
                        ))}
                      </div>
                      <p className="text-[10px] text-slate-400 italic pt-1 border-t border-slate-200">
                        {ai4iExplanation.disclaimer}
                      </p>
                    </div>
                  )}
                </div>
              </div>
            ) : (
              <div className="bg-white p-12 rounded-xl border border-slate-200 shadow-sm text-center text-slate-500 space-y-2">
                <Stethoscope className="w-10 h-10 text-slate-300 mx-auto" />
                <p className="text-sm font-medium text-slate-700">Awaiting AI4I Diagnostic Run</p>
                <p className="text-xs max-w-sm mx-auto">
                  Configure sensor parameters on the left or select a quick test preset to compute failure risk.
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* =====================================================================
          CWRU BEARING VIBRATION DIAGNOSTICS SECTION
      ===================================================================== */}
      {activeTrack === "cwru" && (
        <div className="space-y-6">
          {/* Research Gating Alert Banner */}
          {!cwruResearchEnabled && (
            <div className="p-4 bg-amber-50 border border-amber-200 rounded-xl flex items-start gap-3">
              <ShieldAlert className="w-5 h-5 text-amber-600 flex-shrink-0 mt-0.5" />
              <div className="text-xs text-amber-800 space-y-1">
                <p className="font-semibold text-amber-900">
                  CWRU Research Inference Gated by Access Control
                </p>
                <p>
                  CWRU bearing fault inference is restricted to approved research environments. To activate local research evaluation, launch the backend with:
                </p>
                <pre className="p-2 bg-amber-100/70 rounded font-mono text-[11px] text-amber-900">
                  ENABLE_CWRU_RESEARCH_INFERENCE=true uvicorn app:app --port 8000
                </pre>
              </div>
            </div>
          )}

          {/* Subtask Selector & Presets */}
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-100">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Diagnostic Task Mode</h3>
                <p className="text-xs text-slate-500">
                  Select between comprehensive health state classification or fault-mode diagnosis.
                </p>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setCwruTask("cwru_bearing_fault_4class");
                    if (onTaskChange) onTaskChange("cwru_bearing_fault_4class");
                  }}
                  className={`px-3 py-1.5 text-xs rounded-lg font-medium transition border ${
                    cwruTask === "cwru_bearing_fault_4class"
                      ? "bg-indigo-600 text-white border-indigo-600 shadow-xs"
                      : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                  }`}
                >
                  Four-Class Health State
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setCwruTask("cwru_bearing_fault_3class");
                    if (onTaskChange) onTaskChange("cwru_bearing_fault_3class");
                  }}
                  className={`px-3 py-1.5 text-xs rounded-lg font-medium transition border ${
                    cwruTask === "cwru_bearing_fault_3class"
                      ? "bg-indigo-600 text-white border-indigo-600 shadow-xs"
                      : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                  }`}
                >
                  Three-Class Fault Mode
                </button>
              </div>
            </div>

            {/* Presets */}
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label className="block text-[11px] font-semibold text-slate-600 uppercase">
                  Benchmark Observation Presets (CWRU Features V1)
                </label>
                <span className="text-[10px] text-slate-400">Source: cwru_features_v1.csv</span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                <button
                  type="button"
                  onClick={() => handleCWRUPreset("normal")}
                  className={`px-2.5 py-2 text-xs rounded-lg text-left transition border ${
                    activeCWRUPreset === "normal"
                      ? "bg-emerald-100 border-emerald-400 text-emerald-900 font-semibold ring-1 ring-emerald-400"
                      : "bg-emerald-50 hover:bg-emerald-100 border-emerald-200 text-emerald-800"
                  }`}
                >
                  <div className="font-semibold">Normal Baseline</div>
                  <div className="text-[10px] opacity-75 font-mono">Rec 97 · 0 HP</div>
                </button>
                <button
                  type="button"
                  onClick={() => handleCWRUPreset("inner_race")}
                  className={`px-2.5 py-2 text-xs rounded-lg text-left transition border ${
                    activeCWRUPreset === "inner_race"
                      ? "bg-amber-100 border-amber-400 text-amber-900 font-semibold ring-1 ring-amber-400"
                      : "bg-amber-50 hover:bg-amber-100 border-amber-200 text-amber-800"
                  }`}
                >
                  <div className="font-semibold">Inner Race Fault</div>
                  <div className="text-[10px] opacity-75 font-mono">Rec 105 · 0.007&quot;</div>
                </button>
                <button
                  type="button"
                  onClick={() => handleCWRUPreset("ball")}
                  className={`px-2.5 py-2 text-xs rounded-lg text-left transition border ${
                    activeCWRUPreset === "ball"
                      ? "bg-blue-100 border-blue-400 text-blue-900 font-semibold ring-1 ring-blue-400"
                      : "bg-blue-50 hover:bg-blue-100 border-blue-200 text-blue-800"
                  }`}
                >
                  <div className="font-semibold">Ball Fault</div>
                  <div className="text-[10px] opacity-75 font-mono">Rec 118 · 0.007&quot;</div>
                </button>
                <button
                  type="button"
                  onClick={() => handleCWRUPreset("outer_race")}
                  className={`px-2.5 py-2 text-xs rounded-lg text-left transition border ${
                    activeCWRUPreset === "outer_race"
                      ? "bg-purple-100 border-purple-400 text-purple-900 font-semibold ring-1 ring-purple-400"
                      : "bg-purple-50 hover:bg-purple-100 border-purple-200 text-purple-800"
                  }`}
                >
                  <div className="font-semibold">Outer Race Fault</div>
                  <div className="text-[10px] opacity-75 font-mono">Rec 130 · 0.007&quot;</div>
                </button>
              </div>

              {/* Provenance Metadata Box */}
              {activeCWRUPreset && (
                <div className="mt-3 p-3 bg-slate-50 border border-slate-200 rounded-lg text-xs space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-semibold text-slate-800">
                    <span className="flex items-center gap-1.5">
                      <Info className="w-3.5 h-3.5 text-indigo-600" />
                      Loaded Benchmark Observation: {CWRU_BENCHMARK_PRESETS[activeCWRUPreset].name}
                    </span>
                    <span className="font-mono text-[10px] bg-slate-200 px-1.5 py-0.5 rounded text-slate-700">
                      Truth: {CWRU_BENCHMARK_PRESETS[activeCWRUPreset].provenance.ground_truth_class}
                    </span>
                  </div>
                  <p className="text-[10px] text-slate-500 font-mono">
                    Recording: #{CWRU_BENCHMARK_PRESETS[activeCWRUPreset].provenance.recording_id} · Window Index: {CWRU_BENCHMARK_PRESETS[activeCWRUPreset].provenance.window_index} · Load: {CWRU_BENCHMARK_PRESETS[activeCWRUPreset].provenance.motor_load_hp} HP ({CWRU_BENCHMARK_PRESETS[activeCWRUPreset].provenance.nominal_rpm} RPM) · Defect: {CWRU_BENCHMARK_PRESETS[activeCWRUPreset].provenance.defect_diameter}
                  </p>
                  <p className="text-[10px] text-slate-400 italic">
                    Historical record from accepted CWRU dataset; not a live machinery measurement. Ground truth is provided for benchmarking verification only.
                  </p>
                </div>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* 16 Feature Input Form (7 cols) */}
            <div className="lg:col-span-7 bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                <h3 className="text-sm font-semibold text-slate-900">
                  Feature Schema: cwru_time_freq_16feat_v1
                </h3>
                <span className="text-[10px] font-mono text-slate-500">Exact 16 Features</span>
              </div>

              <form onSubmit={handleCWRUPredict} className="space-y-4">
                {/* Column 1: Time Domain Moments */}
                <div>
                  <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider mb-2 flex items-center gap-1.5">
                    <Activity className="w-3.5 h-3.5 text-indigo-500" />
                    Time-Domain Statistical Moments (8 Features)
                  </h4>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">RMS [g]</label>
                      <input
                        type="number"
                        step="0.001"
                        value={cwruFeatures.de_rms}
                        onChange={(e) => handleCWRUFeatureChange("de_rms", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Peak-to-Peak [g]</label>
                      <input
                        type="number"
                        step="0.001"
                        value={cwruFeatures.de_peak_to_peak}
                        onChange={(e) => handleCWRUFeatureChange("de_peak_to_peak", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Kurtosis [-]</label>
                      <input
                        type="number"
                        step="0.01"
                        value={cwruFeatures.de_kurtosis}
                        onChange={(e) => handleCWRUFeatureChange("de_kurtosis", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Skewness [-]</label>
                      <input
                        type="number"
                        step="0.001"
                        value={cwruFeatures.de_skewness}
                        onChange={(e) => handleCWRUFeatureChange("de_skewness", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Crest Factor [-]</label>
                      <input
                        type="number"
                        step="0.01"
                        value={cwruFeatures.de_crest_factor}
                        onChange={(e) => handleCWRUFeatureChange("de_crest_factor", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Shape Factor [-]</label>
                      <input
                        type="number"
                        step="0.01"
                        value={cwruFeatures.de_shape_factor}
                        onChange={(e) => handleCWRUFeatureChange("de_shape_factor", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Impulse Factor [-]</label>
                      <input
                        type="number"
                        step="0.01"
                        value={cwruFeatures.de_impulse_factor}
                        onChange={(e) => handleCWRUFeatureChange("de_impulse_factor", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Margin Factor [-]</label>
                      <input
                        type="number"
                        step="0.01"
                        value={cwruFeatures.de_margin_factor}
                        onChange={(e) => handleCWRUFeatureChange("de_margin_factor", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                  </div>
                </div>

                {/* Column 2: Frequency & Envelope Features */}
                <div>
                  <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider mb-2 flex items-center gap-1.5">
                    <Zap className="w-3.5 h-3.5 text-amber-500" />
                    Spectral &amp; Fault Envelope Powers (8 Features)
                  </h4>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Spectral Centroid [Hz]</label>
                      <input
                        type="number"
                        step="1"
                        value={cwruFeatures.spectral_centroid}
                        onChange={(e) => handleCWRUFeatureChange("spectral_centroid", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Spectral Spread [Hz]</label>
                      <input
                        type="number"
                        step="1"
                        value={cwruFeatures.spectral_spread}
                        onChange={(e) => handleCWRUFeatureChange("spectral_spread", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Resonance Band Magnitude Kurtosis [-]</label>
                      <input
                        type="number"
                        step="0.01"
                        value={cwruFeatures.resonance_band_magnitude_kurtosis}
                        onChange={(e) => handleCWRUFeatureChange("resonance_band_magnitude_kurtosis", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">BPFO Envelope Power</label>
                      <input
                        type="number"
                        step="any"
                        value={cwruFeatures.bpfo_envelope_power}
                        onChange={(e) => handleCWRUFeatureChange("bpfo_envelope_power", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">BPFI Envelope Power</label>
                      <input
                        type="number"
                        step="any"
                        value={cwruFeatures.bpfi_envelope_power}
                        onChange={(e) => handleCWRUFeatureChange("bpfi_envelope_power", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">2BSF Envelope Power</label>
                      <input
                        type="number"
                        step="any"
                        value={cwruFeatures.two_bsf_envelope_power}
                        onChange={(e) => handleCWRUFeatureChange("two_bsf_envelope_power", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">Shaft Harmonics Ratio [-]</label>
                      <input
                        type="number"
                        step="any"
                        value={cwruFeatures.shaft_harmonics_ratio}
                        onChange={(e) => handleCWRUFeatureChange("shaft_harmonics_ratio", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-slate-500 mb-0.5">High Freq Ratio [-]</label>
                      <input
                        type="number"
                        step="0.001"
                        value={cwruFeatures.high_freq_resonance_ratio}
                        onChange={(e) => handleCWRUFeatureChange("high_freq_resonance_ratio", e.target.value)}
                        className="w-full text-xs font-mono border border-slate-300 rounded px-2 py-1 bg-slate-50"
                      />
                    </div>
                  </div>
                </div>

                {cwruError && (
                  <div className="p-3 bg-rose-50 border border-rose-200 text-rose-700 rounded-lg text-xs flex items-start gap-2" role="alert">
                    <AlertCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />
                    <span>{cwruError}</span>
                  </div>
                )}

                {!canOperate && (
                  <p className="text-[11px] text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5" data-testid="cwru-role-notice">
                    Executing CWRU research inference requires OPERATOR role or higher.
                  </p>
                )}

                <button
                  type="submit"
                  disabled={cwruLoading || !canOperate || !cwruResearchEnabled}
                  title={
                    !canOperate
                      ? "Requires OPERATOR role or higher"
                      : !cwruResearchEnabled
                      ? "Research inference is unavailable (ENABLE_CWRU_RESEARCH_INFERENCE=false)"
                      : "Run CWRU bearing diagnosis"
                  }
                  className="w-full py-2 bg-indigo-600 hover:bg-indigo-700 text-white rounded-lg text-xs font-semibold transition flex items-center justify-center gap-2 shadow-xs disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {cwruLoading ? "Executing Research Inference..." : "Run CWRU Bearing Diagnosis"}
                </button>
              </form>
            </div>

            {/* Results Column (5 cols) */}
            <div className="lg:col-span-5 space-y-4">
              {cwruPrediction && cwruPrediction.predictions.length > 0 ? (
                <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
                  <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                    <span className="text-xs font-semibold text-slate-500 uppercase">Diagnosis Result</span>
                    <span className="text-[10px] font-mono text-slate-400">
                      Task: {cwruPrediction.task_id}
                    </span>
                  </div>

                  {/* Predicted Class Hero */}
                  {(() => {
                    const pred = cwruPrediction.predictions[0];
                    const is3Class = cwruTask === "cwru_bearing_fault_3class";
                    const isNormal = pred.predicted_class === "Normal";
                    return (
                      <div
                        className={`p-4 rounded-xl border flex items-center justify-between ${
                          is3Class
                            ? "bg-indigo-50 border-indigo-200 text-indigo-950"
                            : isNormal
                            ? "bg-emerald-50 border-emerald-200 text-emerald-900"
                            : "bg-rose-50 border-rose-200 text-rose-900"
                        }`}
                      >
                        <div className="flex items-center gap-3">
                          {is3Class ? (
                            <Wrench className="w-8 h-8 text-indigo-600" />
                          ) : isNormal ? (
                            <CheckCircle2 className="w-8 h-8 text-emerald-600" />
                          ) : (
                            <AlertTriangle className="w-8 h-8 text-rose-600" />
                          )}
                          <div>
                            <span className="text-[10px] uppercase tracking-wider font-semibold opacity-75">
                              {is3Class ? "Fault-Mode Identification (Normal Excluded)" : "Diagnosed State"}
                            </span>
                            <h4 className="text-lg font-bold">{pred.predicted_class}</h4>
                          </div>
                        </div>
                        <div className="text-right font-mono text-xs">
                          <span className="bg-white/80 px-2 py-1 rounded border border-slate-200 font-semibold">
                            {is3Class ? "FAULT MODE DIAGNOSIS" : isNormal ? "HEALTHY BASELINE" : "FAULT DETECTED"}
                          </span>
                        </div>
                      </div>
                    );
                  })()}

                  {/* Prominent UNCALIBRATED Notice */}
                  <div className="p-3 bg-amber-50 border border-amber-200 rounded-lg text-xs text-amber-900 space-y-1">
                    <div className="flex items-center gap-1.5 font-bold text-amber-800">
                      <AlertTriangle className="w-3.5 h-3.5" />
                      <span>UNCALIBRATED PROBABILITY DISTRIBUTION</span>
                    </div>
                    <p className="text-[11px] leading-relaxed text-amber-800/90">
                      Raw tree-ensemble frequencies; do not interpret as true physical certainty. Research benchmark models require external calibration for safety-critical deployment.
                    </p>
                  </div>

                  {/* Class Score Breakdown Bars */}
                  <div className="space-y-2 pt-1">
                    <span className="text-xs font-semibold text-slate-700">Class Score Distribution:</span>
                    {Object.entries(cwruPrediction.predictions[0].class_scores).map(([cls, score]) => (
                      <div key={cls} className="space-y-0.5">
                        <div className="flex justify-between text-xs font-mono">
                          <span className="text-slate-600">{cls}</span>
                          <span className="font-semibold text-slate-800">{(score * 100).toFixed(1)}%</span>
                        </div>
                        <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              cls === "Normal"
                                ? "bg-emerald-500"
                                : cls === cwruPrediction.predictions[0].predicted_class
                                ? "bg-rose-500"
                                : "bg-indigo-400"
                            }`}
                            style={{ width: `${Math.min(100, Math.max(0, score * 100))}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Research Limitations Disclosures */}
                  <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg text-[11px] text-slate-600 space-y-1.5">
                    <div className="flex items-center gap-1 font-semibold text-slate-800">
                      <Info className="w-3.5 h-3.5 text-slate-500" />
                      <span>Accepted Model Limitations:</span>
                    </div>
                    <ul className="list-disc list-inside space-y-0.5 text-slate-500">
                      {cwruTask === "cwru_bearing_fault_4class" ? (
                        <li>Normal baseline contains 1 physical specimen; does not support specimen-disjoint 4-class generalization.</li>
                      ) : (
                        <li>Normal class is strictly excluded; must NEVER be used for healthy-vs-faulty discrimination.</li>
                      )}
                      <li>Sensitivity drop on 0.014&quot; defect depths due to test rig amplitude attenuation.</li>
                      <li>Not certified as general-purpose diagnostic model for unseeded industrial bearings.</li>
                    </ul>
                  </div>

                  {/* CWRU Explainability Section */}
                  <div className="pt-2 border-t border-slate-100 space-y-2">
                    <button
                      type="button"
                      onClick={() => void handleExplainCWRU()}
                      disabled={cwruExplainLoading || !canOperate || !cwruResearchEnabled}
                      title={
                        !canOperate
                          ? "Requires OPERATOR role or higher"
                          : !cwruResearchEnabled
                          ? "Research inference is unavailable (ENABLE_CWRU_RESEARCH_INFERENCE=false)"
                          : "Explain CWRU diagnosis"
                      }
                      className="w-full py-2 bg-amber-50 hover:bg-amber-100 text-amber-800 font-semibold rounded-lg text-xs flex items-center justify-center gap-1.5 transition border border-amber-200 disabled:opacity-50 disabled:cursor-not-allowed"
                    >
                      <Sliders className="w-3.5 h-3.5" />
                      <span>{cwruExplainLoading ? "Computing CWRU Attributions..." : "Explain CWRU Diagnosis"}</span>
                    </button>

                    {cwruExplainError && (
                      <div className="p-2.5 bg-rose-50 border border-rose-200 text-rose-700 rounded-lg text-xs flex items-start gap-2" role="alert">
                        <AlertCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />
                        <span>{cwruExplainError}</span>
                      </div>
                    )}

                    {cwruExplanation && (
                      <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg space-y-2">
                        <div className="flex items-center justify-between text-xs font-semibold text-slate-800">
                          <span>Top Vibration Attributions:</span>
                          <span className="font-mono text-[10px] text-slate-500">Base: {(cwruExplanation.base_value * 100).toFixed(1)}%</span>
                        </div>
                        <div className="space-y-1">
                          {cwruExplanation.feature_attributions.slice(0, 6).map((attr) => (
                            <div key={attr.feature_name} className="flex items-center justify-between text-xs font-mono">
                              <span className="text-slate-600 truncate max-w-[180px]">{attr.feature_name}:</span>
                              <span className={`font-semibold ${attr.attribution_value > 0 ? "text-rose-600" : "text-emerald-600"}`}>
                                {attr.attribution_value > 0 ? `+${(attr.attribution_value * 100).toFixed(2)}%` : `${(attr.attribution_value * 100).toFixed(2)}%`}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <div className="bg-white p-12 rounded-xl border border-slate-200 shadow-sm text-center text-slate-500 space-y-2">
                  <Activity className="w-10 h-10 text-slate-300 mx-auto" />
                  <p className="text-sm font-medium text-slate-700">Awaiting CWRU Bearing Diagnosis</p>
                  <p className="text-xs max-w-sm mx-auto">
                    Select a seeded fault preset or edit the 16 vibration features on the left to execute research benchmark inference.
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* =====================================================================
          STAGE 4B: OPERATIONAL ANOMALY & ALERT MANAGEMENT SECTION
      ===================================================================== */}
      {activeTrack === "operational" && (() => {
        const rawScore = diagSummary?.current_anomaly_score;
        const hasValidScore = typeof rawScore === "number" && Number.isFinite(rawScore);
        const clampedScore = hasValidScore ? Math.min(1, Math.max(0, rawScore)) : null;
        const scorePctText = clampedScore !== null ? `${(clampedScore * 100).toFixed(1)}%` : "--%";
        const scoreIntText = clampedScore !== null ? `${Math.round(clampedScore * 100)}` : "--";
        const anomalyLevel = diagSummary?.current_anomaly_level || "UNKNOWN";
        const deviations = Array.isArray(diagSummary?.feature_deviations)
          ? diagSummary.feature_deviations
          : [];
        const elevatedDeviations = deviations.filter(
          (d) => typeof d.z_score === "number" && Number.isFinite(d.z_score) && d.z_score > 2.0
        );

        let conditionNarrative = "Diagnostic summary unavailable. Refresh to retrieve live operational telemetry status.";
        if (diagSummary) {
          const topDev = elevatedDeviations[0];
          const baseNarrative = `Anomaly level: ${anomalyLevel} · Asset status: ${diagSummary.operating_status} · Data quality: ${diagSummary.data_quality_status} · ${diagSummary.active_alerts_count} unresolved alert(s).`;
          conditionNarrative = topDev
            ? `${baseNarrative} Highest robust deviation: ${topDev.feature_name} (${topDev.z_score.toFixed(1)}σ ${topDev.direction}).`
            : `${baseNarrative} No features exceed the 2.0σ robust z-score tolerance threshold.`;
        }

        return (
        <div className="space-y-6">
          {diagError && (
            <div className="p-3 bg-rose-50 border border-rose-200 text-rose-700 rounded-lg text-xs flex items-center gap-2" role="alert">
              <AlertCircle className="w-4 h-4 flex-shrink-0" />
              <span>{diagError}</span>
            </div>
          )}

          {/* Asset Summary & Anomaly Score Card */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Anomaly Gauge & Status (4 cols) */}
            <div className="lg:col-span-4 bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                <h3 className="text-sm font-semibold text-slate-900">Machinery Health Status</h3>
                <span className="text-[10px] font-mono text-slate-400">PUMP-01 (Illustrative Synthetic Testbed)</span>
              </div>

              {/* Anomaly Score Display */}
              <div className="p-4 rounded-xl border border-slate-100 bg-slate-50 flex items-center justify-between">
                <div>
                  <span className="text-[10px] uppercase tracking-wider font-semibold text-slate-500">Anomaly Index</span>
                  <div className="text-2xl font-mono font-bold text-slate-900 mt-0.5" data-testid="operational-anomaly-score">
                    {scorePctText}
                  </div>
                  <p className="text-[10px] text-slate-400 mt-0.5 italic">Configured development heuristics; not ISO 10816 certified boundaries.</p>
                  <span
                    data-testid="operational-anomaly-level"
                    className={`inline-block mt-1 px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                      anomalyLevel === "CRITICAL"
                        ? "bg-rose-100 text-rose-800"
                        : anomalyLevel === "HIGH"
                        ? "bg-rose-50 text-rose-700"
                        : anomalyLevel === "MODERATE"
                        ? "bg-amber-100 text-amber-800"
                        : anomalyLevel === "LOW"
                        ? "bg-blue-100 text-blue-800"
                        : anomalyLevel === "NORMAL"
                        ? "bg-emerald-100 text-emerald-800"
                        : "bg-slate-200 text-slate-700"
                    }`}
                  >
                    {anomalyLevel}
                  </span>
                </div>

                <div className="w-16 h-16 rounded-full border-4 border-slate-200 flex items-center justify-center font-bold text-xs text-slate-600">
                  {scoreIntText}
                </div>
              </div>

              {/* Derived Telemetry Condition Assessment */}
              <div className="p-3 bg-blue-50 border border-blue-200 rounded-lg text-xs text-blue-900 space-y-1">
                <div className="flex items-center gap-1 font-semibold text-blue-950">
                  <Info className="w-3.5 h-3.5 text-blue-600" />
                  <span>Telemetry Status Summary (Derived):</span>
                </div>
                <p className="text-[11px] leading-relaxed" data-testid="operational-condition-narrative">
                  {conditionNarrative}
                </p>
              </div>

              <button
                type="button"
                onClick={loadDiagSummary}
                disabled={diagLoading}
                className="w-full py-2 bg-slate-100 hover:bg-slate-200 text-slate-700 font-semibold rounded-lg text-xs flex items-center justify-center gap-1.5 transition disabled:opacity-50"
              >
                <RotateCcw className={`w-3.5 h-3.5 ${diagLoading ? "animate-spin" : ""}`} />
                <span>Refresh Diagnostics</span>
              </button>
            </div>

            {/* Contributing Features (8 cols) */}
            <div className="lg:col-span-8 bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">Baseline Feature Deviations (Robust Z-Scores)</h3>
                  <p className="text-xs text-slate-400">Features ranked by statistical deviation from nominal median</p>
                </div>
                <span className="text-[10px] font-mono text-slate-400">Tolerance Threshold: 2.0σ</span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 font-medium">
                      <th className="pb-2">Feature Name</th>
                      <th className="pb-2">Current Value</th>
                      <th className="pb-2">Baseline Median</th>
                      <th className="pb-2">Deviation (Z-Score)</th>
                      <th className="pb-2 text-right">Direction</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {deviations.length > 0 ? (
                      deviations.map((feat) => {
                        const validCurrent = typeof feat.current_value === "number" && Number.isFinite(feat.current_value);
                        const validMedian = typeof feat.baseline_median === "number" && Number.isFinite(feat.baseline_median);
                        const validZ = typeof feat.z_score === "number" && Number.isFinite(feat.z_score);
                        return (
                          <tr key={feat.feature_name} className="hover:bg-slate-50 font-mono text-[11px]">
                            <td className="py-2.5 font-sans font-medium text-slate-800">{feat.feature_name}</td>
                            <td className="py-2.5 text-slate-700">{validCurrent ? feat.current_value.toFixed(3) : "--"}</td>
                            <td className="py-2.5 text-slate-500">{validMedian ? feat.baseline_median.toFixed(3) : "--"}</td>
                            <td className="py-2.5">
                              <span
                                className={`px-1.5 py-0.5 rounded font-semibold ${
                                  validZ && feat.z_score > 3.0
                                    ? "bg-rose-100 text-rose-700"
                                    : validZ && feat.z_score > 2.0
                                    ? "bg-amber-100 text-amber-700"
                                    : "text-slate-600"
                                }`}
                              >
                                {validZ ? `${feat.z_score.toFixed(1)}σ` : "--"}
                              </span>
                            </td>
                            <td className="py-2.5 text-right font-sans font-semibold">
                              <span className={feat.direction === "HIGH" ? "text-rose-600" : "text-blue-600"}>
                                {feat.direction}
                              </span>
                            </td>
                          </tr>
                        );
                      })
                    ) : (
                      <tr>
                        <td colSpan={5} className="py-6 text-center text-slate-400 font-sans">
                          No anomalous feature deviations currently detected.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Active Alerts Table */}
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <div className="flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-amber-600" />
                <h3 className="text-sm font-semibold text-slate-900">
                  Active Machinery Alerts & Lifecycle State Machine
                </h3>
              </div>
              <span className="text-xs bg-slate-100 px-2.5 py-0.5 rounded-full font-mono text-slate-600">
                {diagSummary?.active_alerts_count || 0} Unresolved Alerts
              </span>
            </div>

            {alertError && (
              <div className="p-3 bg-rose-50 border border-rose-200 text-rose-700 rounded-lg text-xs flex items-center gap-2" role="alert">
                <AlertCircle className="w-4 h-4 flex-shrink-0" />
                <span>{alertError}</span>
              </div>
            )}

            {diagSummary?.active_alerts && diagSummary.active_alerts.length > 0 ? (
              <div className="divide-y divide-slate-100">
                {diagSummary.active_alerts.map((alert) => (
                  <div key={alert.alert_id} className="py-3 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
                    <div className="space-y-1">
                      <div className="flex items-center gap-2">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                            alert.severity === "CRITICAL"
                              ? "bg-rose-100 text-rose-800"
                              : alert.severity === "HIGH"
                              ? "bg-amber-100 text-amber-800"
                              : "bg-blue-100 text-blue-800"
                          }`}
                        >
                          {alert.severity}
                        </span>
                        <h4 className="text-xs font-bold text-slate-900">{alert.title}</h4>
                        <span className="text-[10px] text-slate-400 font-mono">
                          {new Date(alert.created_at).toLocaleTimeString()}
                        </span>
                      </div>
                      <p className="text-xs text-slate-600">{alert.description}</p>
                      {alert.acknowledged_by && (
                        <p className="text-[10px] text-indigo-600 font-medium">
                          Acknowledged by: {alert.acknowledged_by}
                        </p>
                      )}
                    </div>

                    <div className="flex items-center gap-2">
                      {alert.status === "CREATED" && (
                        <button
                          type="button"
                          onClick={() => void handleAcknowledgeAlert(alert.alert_id)}
                          disabled={!canOperate || alertActionLoadingId !== null}
                          title={!canOperate ? "Requires OPERATOR role or higher" : "Acknowledge alert"}
                          className="px-3 py-1.5 bg-amber-600 hover:bg-amber-700 text-white rounded-lg text-xs font-semibold transition disabled:opacity-40 disabled:cursor-not-allowed"
                        >
                          {alertActionLoadingId === alert.alert_id ? "Acknowledging..." : "Acknowledge"}
                        </button>
                      )}
                      {(alert.status === "ACKNOWLEDGED" || alert.status === "INVESTIGATING") && (
                        <button
                          type="button"
                          onClick={() => void handleResolveAlert(alert.alert_id)}
                          disabled={!canMaintain || alertActionLoadingId !== null}
                          title={!canMaintain ? "Requires MAINTAINER role or higher" : "Mark alert resolved"}
                          className="px-3 py-1.5 bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg text-xs font-semibold transition disabled:opacity-40 disabled:cursor-not-allowed"
                        >
                          {alertActionLoadingId === alert.alert_id ? "Resolving..." : "Mark Resolved"}
                        </button>
                      )}
                      <span className="text-[10px] font-mono px-2 py-1 bg-slate-100 rounded text-slate-600 font-semibold">
                        {alert.status}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="py-8 text-center text-slate-400 space-y-2">
                <CheckCircle2 className="w-8 h-8 text-emerald-500 mx-auto" />
                <p className="text-xs font-medium text-slate-600">No Active Alerts</p>
                <p className="text-[11px] text-slate-400">All machinery sensors are reporting nominal parameters without threshold violations.</p>
              </div>
            )}
          </div>
        </div>
        );
      })()}
    </div>
  );
}
