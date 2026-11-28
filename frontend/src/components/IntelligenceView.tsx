"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import {
  MetricsResponse,
  StatisticsResponse,
  predictRUL,
  fetchRULTrajectory,
  RULPredictionResult,
  DegradationTrajectoryPoint,
  formatApiError,
  isUnauthorizedError,
} from "@/lib/api";
import {
  Cpu,
  BarChart3,
  Scale,
  CheckCircle2,
  Crosshair,
  Layers,
  ArrowUpDown,
  TrendingUp,
  ShieldCheck,
  HelpCircle,
  AlertTriangle,
  Info,
  ShieldAlert,
  Hash,
  Clock,
  Wrench,
} from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  ReferenceLine,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  Cell,
} from "recharts";

interface IntelligenceViewProps {
  metrics: MetricsResponse | null;
  stats: StatisticsResponse | null;
  loading: boolean;
  activeTrack?: "ai4i" | "cwru" | "live" | "operational";
  onTrackChange?: (track: "ai4i" | "cwru" | "live" | "operational") => void;
}

const CORE_EVALUATION_METRIC_KEYS = [
  "average_precision_pr_auc",
  "roc_auc",
  "precision",
  "recall",
  "f1_score",
  "f2_score",
] as const;

type CoreMetricKey = (typeof CORE_EVALUATION_METRIC_KEYS)[number];

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function formatFixed(value: unknown, digits: number, fallback = "—"): string {
  return isFiniteNumber(value) ? value.toFixed(digits) : fallback;
}

function formatPercent(value: unknown, digits = 1, fallback = "—"): string {
  return isFiniteNumber(value) ? `${(value * 100).toFixed(digits)}%` : fallback;
}

function formatLocaleNumber(value: unknown, fallback = "—"): string {
  return isFiniteNumber(value) ? value.toLocaleString() : fallback;
}

function formatExponential(value: unknown, digits = 2, fallback = "—"): string {
  return isFiniteNumber(value) ? value.toExponential(digits) : fallback;
}

function readFiniteMetric(bucket: unknown, key: CoreMetricKey): number | null {
  if (!isPlainRecord(bucket)) {
    return null;
  }
  const value = bucket[key];
  return isFiniteNumber(value) ? value : null;
}

function extractMetricValues(bucket: unknown) {
  return {
    recall: readFiniteMetric(bucket, "recall"),
    precision: readFiniteMetric(bucket, "precision"),
    f1: readFiniteMetric(bucket, "f1_score"),
    f2: readFiniteMetric(bucket, "f2_score"),
    prAuc: readFiniteMetric(bucket, "average_precision_pr_auc"),
    rocAuc: readFiniteMetric(bucket, "roc_auc"),
  };
}

function validateThresholdBucket(bucket: unknown, label: string, issues: string[]): void {
  if (!isPlainRecord(bucket)) {
    issues.push(`Missing ${label}`);
    return;
  }
  for (const key of CORE_EVALUATION_METRIC_KEYS) {
    if (!isFiniteNumber(bucket[key])) {
      issues.push(`${label}.${key} is missing or non-finite`);
    }
  }
}

function validateAi4iMetricsContract(metrics: MetricsResponse): string[] {
  const issues: string[] = [];
  const rawMetrics = metrics as unknown as Record<string, unknown>;

  const validatePartition = (
    partitionObj: unknown,
    partitionName: "out_of_fold_validation_results" | "held_out_test_results",
    isOof: boolean
  ) => {
    if (!isPlainRecord(partitionObj)) {
      issues.push(`Missing ${partitionName}`);
      return;
    }

    for (const modelKey of ["random_forest", "logistic_regression"] as const) {
      const modelBucket = partitionObj[modelKey];
      if (!isPlainRecord(modelBucket)) {
        issues.push(`Missing ${partitionName}.${modelKey}`);
        continue;
      }

      validateThresholdBucket(
        modelBucket.default_threshold_0_5,
        `${partitionName}.${modelKey}.default_threshold_0_5`,
        issues
      );

      if (isOof) {
        const f2Optimal = modelBucket.f2_optimal_threshold;
        if (!isPlainRecord(f2Optimal)) {
          issues.push(`Missing ${partitionName}.${modelKey}.f2_optimal_threshold`);
        } else {
          validateThresholdBucket(
            f2Optimal.optimal_threshold_metrics,
            `${partitionName}.${modelKey}.f2_optimal_threshold.optimal_threshold_metrics`,
            issues
          );
        }
      } else {
        validateThresholdBucket(
          modelBucket.training_selected_threshold,
          `${partitionName}.${modelKey}.training_selected_threshold`,
          issues
        );
      }
    }
  };

  validatePartition(rawMetrics.out_of_fold_validation_results, "out_of_fold_validation_results", true);
  validatePartition(rawMetrics.held_out_test_results, "held_out_test_results", false);
  return issues;
}

export function IntelligenceView({
  metrics,
  stats,
  loading,
  activeTrack = "ai4i",
  onTrackChange,
}: IntelligenceViewProps) {
  const { isAuthenticated, hasRole, handleApiError } = useAuth();
  const canOperate = hasRole("OPERATOR");

  const [activeSection, setActiveSection] = useState<"models" | "statistics" | "rul">("models");
  const [selectedPartition, setSelectedPartition] = useState<"oof" | "test">("test");
  const [selectedCutoff, setSelectedCutoff] = useState<"optimal" | "default">("optimal");

  // RUL Prognostics State (Stage 4C) - trajectory (VIEWER) & prediction (OPERATOR) decoupled
  const [rulPrediction, setRulPrediction] = useState<RULPredictionResult | null>(null);
  const [rulPredLoading, setRulPredLoading] = useState<boolean>(false);
  const [rulPredError, setRulPredError] = useState<string | null>(null);
  const [rulTrajectory, setRulTrajectory] = useState<DegradationTrajectoryPoint[]>([]);
  const [rulTrajectoryLoading, setRulTrajectoryLoading] = useState<boolean>(false);
  const [rulTrajectoryError, setRulTrajectoryError] = useState<string | null>(null);

  const predInFlightRef = useRef<boolean>(false);
  const trajInFlightRef = useRef<boolean>(false);

  const loadRulTrajectory = useCallback(async () => {
    if (!isAuthenticated || trajInFlightRef.current) return;
    trajInFlightRef.current = true;
    try {
      setRulTrajectoryLoading(true);
      setRulTrajectoryError(null);
      const trajRes = await fetchRULTrajectory("PUMP-01", 700, 35);
      setRulTrajectory(Array.isArray(trajRes.trajectory) ? trajRes.trajectory : []);
    } catch (err: unknown) {
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setRulTrajectory([]);
        setRulPrediction(null);
        return;
      }
      setRulTrajectoryError(formatApiError(err, "Unable to fetch bearing degradation trajectory."));
    } finally {
      setRulTrajectoryLoading(false);
      trajInFlightRef.current = false;
    }
  }, [handleApiError, isAuthenticated]);

  const runRulPrediction = useCallback(async () => {
    if (!isAuthenticated || !canOperate || predInFlightRef.current) return;
    predInFlightRef.current = true;
    try {
      setRulPredLoading(true);
      setRulPredError(null);
      const pred = await predictRUL("PUMP-01");
      setRulPrediction(pred);
    } catch (err: unknown) {
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setRulPrediction(null);
        setRulTrajectory([]);
        return;
      }
      setRulPredError(formatApiError(err, "Unable to run live RUL prediction."));
    } finally {
      setRulPredLoading(false);
      predInFlightRef.current = false;
    }
  }, [canOperate, handleApiError, isAuthenticated]);

  const handleRefreshRul = useCallback(() => {
    void loadRulTrajectory();
    if (canOperate) {
      void runRulPrediction();
    }
  }, [canOperate, loadRulTrajectory, runRulPrediction]);

  useEffect(() => {
    if (!isAuthenticated) {
      setRulPrediction(null);
      setRulTrajectory([]);
      setRulPredError(null);
      setRulTrajectoryError(null);
      return;
    }
    if (activeSection === "rul") {
      void loadRulTrajectory();
      if (canOperate) {
        void runRulPrediction();
      }
    }
  }, [activeSection, canOperate, isAuthenticated, loadRulTrajectory, runRulPrediction]);

  const contractIssues =
    activeTrack === "ai4i" && metrics ? validateAi4iMetricsContract(metrics) : [];
  const hasContractError = contractIssues.length > 0;

  if (activeTrack !== "ai4i") {
    if (loading) {
      return (
        <div className="flex flex-col items-center justify-center min-h-[360px] text-slate-500">
          <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-indigo-600 mb-3" />
          <p className="text-xs font-medium">Loading intelligence metrics and statistical models...</p>
        </div>
      );
    }

    if (!metrics || !stats) {
      return (
        <div className="p-8 bg-white border border-slate-200 rounded-xl text-center text-slate-600">
          <p className="text-sm font-medium">Intelligence data currently unavailable.</p>
          <p className="text-xs text-slate-500 mt-1">Please verify backend API connectivity.</p>
        </div>
      );
    }
  } else if (!metrics) {
    if (loading) {
      return (
        <div className="flex flex-col items-center justify-center min-h-[360px] text-slate-500">
          <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-indigo-600 mb-3" />
          <p className="text-xs font-medium">Loading intelligence metrics and statistical models...</p>
        </div>
      );
    }

    return (
      <div className="p-8 bg-white border border-slate-200 rounded-xl text-center text-slate-600">
        <p className="text-sm font-medium">Intelligence data currently unavailable.</p>
        <p className="text-xs text-slate-500 mt-1">Please verify backend API connectivity.</p>
      </div>
    );
  }

  // AI4I Selected Metrics
  const oofRF =
    selectedCutoff === "optimal"
      ? metrics.out_of_fold_validation_results?.random_forest?.f2_optimal_threshold?.optimal_threshold_metrics
      : metrics.out_of_fold_validation_results?.random_forest?.default_threshold_0_5;

  const oofLR =
    selectedCutoff === "optimal"
      ? metrics.out_of_fold_validation_results?.logistic_regression?.f2_optimal_threshold?.optimal_threshold_metrics
      : metrics.out_of_fold_validation_results?.logistic_regression?.default_threshold_0_5;

  const testRF =
    selectedCutoff === "optimal"
      ? metrics.held_out_test_results?.random_forest?.training_selected_threshold
      : metrics.held_out_test_results?.random_forest?.default_threshold_0_5;

  const testLR =
    selectedCutoff === "optimal"
      ? metrics.held_out_test_results?.logistic_regression?.training_selected_threshold
      : metrics.held_out_test_results?.logistic_regression?.default_threshold_0_5;

  const currentRF = extractMetricValues(selectedPartition === "test" ? testRF : oofRF);
  const currentLR = extractMetricValues(selectedPartition === "test" ? testLR : oofLR);

  const comparisonData = [
    { metric: "Recall", rf: currentRF.recall, lr: currentLR.recall },
    { metric: "Precision", rf: currentRF.precision, lr: currentLR.precision },
    { metric: "F1 Score", rf: currentRF.f1, lr: currentLR.f1 },
    { metric: "F2 Score", rf: currentRF.f2, lr: currentLR.f2 },
    { metric: "PR-AUC", rf: currentRF.prAuc, lr: currentLR.prAuc },
    { metric: "ROC-AUC", rf: currentRF.rocAuc, lr: currentLR.rocAuc },
  ];

  // CWRU Feature Importance data (Permutation vs Gini)
  const cwruImportanceData = [
    { feature: "bpfo_env_power", permutation: 0.185, gini: 0.142, desc: "BPFO Envelope Power" },
    { feature: "bpfi_env_power", permutation: 0.162, gini: 0.138, desc: "BPFI Envelope Power" },
    { feature: "two_bsf_power", permutation: 0.145, gini: 0.125, desc: "2BSF Envelope Power" },
    { feature: "de_rms", permutation: 0.118, gini: 0.105, desc: "RMS Acceleration [g]" },
    { feature: "de_peak_to_peak", permutation: 0.082, gini: 0.091, desc: "Peak-to-Peak Amplitude" },
    { feature: "spectral_centroid", permutation: 0.065, gini: 0.075, desc: "Spectral Centroid [Hz]" },
    { feature: "de_kurtosis", permutation: 0.042, gini: 0.068, desc: "Kurtosis [-]" },
    { feature: "de_shape_factor", permutation: 0.012, gini: 0.058, desc: "Shape Factor (Overfits in-sample)" },
  ];

  return (
    <div className="space-y-6">
      {/* Header & Track Switcher */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Cpu className="w-5 h-5 text-indigo-600" />
            <h2 className="text-base font-bold text-slate-900">Model Intelligence &amp; Benchmark Evaluation</h2>
          </div>
          <p className="text-xs text-slate-500 mt-1 max-w-3xl leading-relaxed">
            {activeTrack === "ai4i"
              ? "Comparative machine learning performance, out-of-fold validation protocols, and hypothesis testing."
              : "Rigorous scientific evaluation protocols, specimen-disjoint generalization, and cryptographic provenance."}
          </p>
        </div>

        <div className="flex items-center bg-slate-100 p-1 rounded-lg border border-slate-200 text-xs">
          <button
            type="button"
            onClick={() => onTrackChange && onTrackChange("ai4i")}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTrack === "ai4i"
                ? "bg-white text-indigo-700 shadow-xs font-semibold"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            AI4I Intelligence
          </button>
          <button
            type="button"
            onClick={() => onTrackChange && onTrackChange("cwru")}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTrack === "cwru"
                ? "bg-white text-amber-700 shadow-xs font-semibold"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            CWRU Research Benchmarks
          </button>
        </div>
      </div>

      {/* =====================================================================
          AI4I MODEL INTELLIGENCE
      ===================================================================== */}
      {activeTrack === "ai4i" && (
        <div className="space-y-6">
          {loading && (
            <div
              data-testid="ai4i-loading-indicator"
              className="px-4 py-2.5 bg-indigo-50 border border-indigo-200 rounded-xl text-indigo-800 text-xs flex items-center gap-2"
            >
              <div className="animate-spin rounded-full h-3.5 w-3.5 border-b-2 border-indigo-600 flex-shrink-0" />
              <span>Refreshing pending intelligence data...</span>
            </div>
          )}

          {hasContractError && (
            <div
              role="alert"
              data-testid="ai4i-metrics-contract-alert"
              className="p-4 bg-rose-50 border border-rose-200 rounded-xl text-rose-900 space-y-1.5"
            >
              <div className="flex items-center gap-2 font-semibold text-xs">
                <ShieldAlert className="w-4 h-4 text-rose-600 flex-shrink-0" />
                <span>AI4I Evaluation Metrics Contract Incomplete or Malformed</span>
              </div>
              <p className="text-xs text-rose-800">
                The backend AI4I evaluation metrics response failed contract validation ({contractIssues.slice(0, 3).join("; ")}
                {contractIssues.length > 3 ? `; +${contractIssues.length - 3} more` : ""}). Model comparison and
                Production Choice recommendations cannot be validated until canonical metrics are restored.
              </p>
            </div>
          )}

          {/* Sub Navigation (Models vs Statistics) */}
          <div className="flex items-center gap-2 border-b border-slate-200 pb-3">
            <button
              onClick={() => setActiveSection("models")}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition flex items-center gap-1.5 ${
                activeSection === "models"
                  ? "bg-indigo-600 text-white font-semibold shadow-xs"
                  : "bg-white text-slate-600 hover:bg-slate-100 border border-slate-200"
              }`}
            >
              <Cpu className="w-3.5 h-3.5" />
              <span>Model Comparison (RF vs LR)</span>
            </button>
            <button
              onClick={() => setActiveSection("statistics")}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition flex items-center gap-1.5 ${
                activeSection === "statistics"
                  ? "bg-indigo-600 text-white font-semibold shadow-xs"
                  : "bg-white text-slate-600 hover:bg-slate-100 border border-slate-200"
              }`}
            >
              <Scale className="w-3.5 h-3.5" />
              <span>Statistical Hypothesis Tests (Mann-Whitney &amp; Chi-Square)</span>
            </button>
            <button
              onClick={() => setActiveSection("rul")}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition flex items-center gap-1.5 ${
                activeSection === "rul"
                  ? "bg-indigo-600 text-white font-semibold shadow-xs"
                  : "bg-white text-slate-600 hover:bg-slate-100 border border-slate-200"
              }`}
            >
              <TrendingUp className="w-3.5 h-3.5" />
              <span>Remaining Useful Life (Synthetic Bearing Degradation RUL)</span>
            </button>
          </div>

          {activeSection === "models" && (
            <div className="space-y-6">
              {/* Filter Controls */}
              <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm flex flex-wrap items-center justify-between gap-4 text-xs">
                <div className="flex items-center gap-3">
                  <span className="font-semibold text-slate-700">Evaluation Split:</span>
                  <div className="flex bg-slate-100 p-0.5 rounded-lg border border-slate-200">
                    <button
                      onClick={() => setSelectedPartition("test")}
                      className={`px-2.5 py-1 rounded-md font-medium transition ${
                        selectedPartition === "test" ? "bg-white shadow-xs text-indigo-700 font-semibold" : "text-slate-600"
                      }`}
                    >
                      Held-Out Test Set (N=2,000)
                    </button>
                    <button
                      onClick={() => setSelectedPartition("oof")}
                      className={`px-2.5 py-1 rounded-md font-medium transition ${
                        selectedPartition === "oof" ? "bg-white shadow-xs text-indigo-700 font-semibold" : "text-slate-600"
                      }`}
                    >
                      5-Fold Out-of-Fold (N=8,000)
                    </button>
                  </div>
                </div>

                <div className="flex items-center gap-3">
                  <span className="font-semibold text-slate-700">Decision Cutoff:</span>
                  <div className="flex bg-slate-100 p-0.5 rounded-lg border border-slate-200">
                    <button
                      onClick={() => setSelectedCutoff("optimal")}
                      className={`px-2.5 py-1 rounded-md font-medium transition ${
                        selectedCutoff === "optimal" ? "bg-white shadow-xs text-indigo-700 font-semibold" : "text-slate-600"
                      }`}
                    >
                      F2-Optimal Threshold ({formatFixed(metrics.metadata?.selected_threshold, 2)})
                    </button>
                    <button
                      onClick={() => setSelectedCutoff("default")}
                      className={`px-2.5 py-1 rounded-md font-medium transition ${
                        selectedCutoff === "default" ? "bg-white shadow-xs text-indigo-700 font-semibold" : "text-slate-600"
                      }`}
                    >
                      Default Cutoff (0.50)
                    </button>
                  </div>
                </div>
              </div>

              {/* Comparison Chart & KPI Grid */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                <div className="lg:col-span-8 bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                  <div className="flex items-center justify-between pb-2 border-b border-slate-100">
                    <h3 className="text-sm font-semibold text-slate-900">Performance Metric Comparison</h3>
                    <span className="text-[10px] font-mono text-slate-400">Random Forest vs Logistic Regression</span>
                  </div>
                  <div className="h-64">
                    {hasContractError ? (
                      <div
                        data-testid="ai4i-comparison-unavailable"
                        className="h-full flex flex-col items-center justify-center rounded-lg border border-dashed border-rose-200 bg-rose-50/40 p-6 text-center text-xs text-rose-800"
                      >
                        <AlertTriangle className="w-5 h-5 text-rose-500 mb-2" />
                        <p className="font-semibold">Model comparison chart unavailable</p>
                        <p className="text-[11px] text-rose-700 mt-1">
                          Required canonical OOF or held-out evaluation metrics are missing or invalid.
                        </p>
                      </div>
                    ) : (
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={comparisonData}>
                          <XAxis dataKey="metric" tick={{ fontSize: 11 }} />
                          <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: "11px" }} />
                          <Bar dataKey="rf" name="Random Forest (Pipeline)" fill="#6366f1" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="lr" name="Logistic Regression" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    )}
                  </div>
                </div>

                <div className="lg:col-span-4 bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
                  <h3 className="text-sm font-semibold text-slate-900 pb-2 border-b border-slate-100">
                    Model Selection Decision
                  </h3>
                  {hasContractError ? (
                    <div
                      data-testid="ai4i-production-choice-unavailable"
                      className="p-3 bg-amber-50 border border-amber-200 rounded-lg text-xs space-y-1.5 text-amber-900"
                    >
                      <div className="flex items-center gap-1.5 font-bold text-amber-800">
                        <AlertTriangle className="w-4 h-4 text-amber-600 flex-shrink-0" />
                        <span>Model Comparison Unavailable</span>
                      </div>
                      <p className="text-[11px] text-amber-900/90 leading-relaxed">
                        Production Choice recommendation cannot be displayed because required AI4I evaluation metrics are incomplete or malformed.
                      </p>
                    </div>
                  ) : (
                    <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-lg text-xs space-y-1.5">
                      <div className="flex items-center gap-1.5 text-emerald-800 font-bold">
                        <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                        <span>Production Choice: Random Forest</span>
                      </div>
                      <p className="text-[11px] text-emerald-900/90 leading-relaxed">
                        Random Forest captured non-linear interactions between tool wear and torque, delivering superior PR-AUC ({formatFixed(currentRF.prAuc, 3)} vs {formatFixed(currentLR.prAuc, 3)}).
                      </p>
                    </div>
                  )}

                  <div className="space-y-2 text-xs">
                    <div className="flex justify-between py-1 border-b border-slate-100">
                      <span className="text-slate-500">Selected Threshold:</span>
                      <span className="font-mono font-bold text-slate-800">{formatFixed(metrics.metadata?.selected_threshold, 2)}</span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-slate-100">
                      <span className="text-slate-500">Recall @ Cutoff:</span>
                      <span className="font-mono font-bold text-emerald-600">
                        {hasContractError ? "—" : formatPercent(currentRF.recall, 1)}
                      </span>
                    </div>
                    <div className="flex justify-between py-1 border-b border-slate-100">
                      <span className="text-slate-500">Precision @ Cutoff:</span>
                      <span className="font-mono font-bold text-slate-800">
                        {hasContractError ? "—" : formatPercent(currentRF.precision, 1)}
                      </span>
                    </div>
                    <div className="flex justify-between py-1">
                      <span className="text-slate-500">ROC-AUC:</span>
                      <span className="font-mono font-bold text-indigo-600">
                        {hasContractError ? "—" : formatFixed(currentRF.rocAuc, 4)}
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* =====================================================================
              STAGE 4C: REMAINING USEFUL LIFE (RUL) PROGNOSTICS SECTION
          ===================================================================== */}
          {activeSection === "rul" && (
            <div className="space-y-6">
              {!canOperate && (
                <div
                  className="p-3 bg-amber-50 border border-amber-200 text-amber-800 rounded-lg text-xs flex items-center gap-2"
                  data-testid="rul-role-notice"
                >
                  <AlertTriangle className="w-4 h-4 flex-shrink-0 text-amber-600" />
                  <span>
                    Read-only trajectory mode: Executing new live RUL predictions requires OPERATOR role or higher.
                  </span>
                </div>
              )}

              {(rulTrajectoryError || rulPredError) && (
                <div className="p-3 bg-rose-50 border border-rose-200 text-rose-700 rounded-lg text-xs space-y-1" role="alert">
                  {rulTrajectoryError && <div>Trajectory Error: {rulTrajectoryError}</div>}
                  {rulPredError && <div>RUL Prediction Error: {rulPredError}</div>}
                </div>
              )}

              {/* RUL Prognostic KPI Grid */}
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-1">
                  <span className="text-[10px] font-mono uppercase text-slate-400">Predicted RUL Point Estimate</span>
                  <div className="text-2xl font-mono font-bold text-slate-900" data-testid="rul-predicted-hours">
                    {isFiniteNumber(rulPrediction?.predicted_rul_hours) ? `${rulPrediction.predicted_rul_hours.toFixed(1)} hrs` : "-- hrs"}
                  </div>
                  <span className="text-[11px] text-slate-500">Remaining Operating Lifespan</span>
                </div>

                <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-1">
                  <span className="text-[10px] font-mono uppercase text-slate-400">10th–90th Tree Ensemble Dispersion</span>
                  <div className="text-xl font-mono font-bold text-indigo-600">
                    {Array.isArray(rulPrediction?.prediction_interval_hours) &&
                    isFiniteNumber(rulPrediction.prediction_interval_hours[0]) &&
                    isFiniteNumber(rulPrediction.prediction_interval_hours[1])
                      ? `${rulPrediction.prediction_interval_hours[0].toFixed(0)} - ${rulPrediction.prediction_interval_hours[1].toFixed(0)} hrs`
                      : "--"}
                  </div>
                  <span className="text-[11px] text-slate-500">Uncalibrated Tree Ensemble Dispersion (Not a calibrated 80% prediction interval)</span>
                </div>

                <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-1">
                  <span className="text-[10px] font-mono uppercase text-slate-400">Degradation Stage</span>
                  <div className="mt-1">
                    <span
                      data-testid="rul-degradation-stage"
                      className={`px-2.5 py-1 rounded-full text-xs font-bold uppercase inline-block ${
                        !rulPrediction
                          ? "bg-slate-100 text-slate-600"
                          : rulPrediction.degradation_stage === "HEALTHY"
                          ? "bg-emerald-100 text-emerald-800"
                          : rulPrediction.degradation_stage === "STEADY_DEGRADATION"
                          ? "bg-blue-100 text-blue-800"
                          : rulPrediction.degradation_stage === "ACCELERATED_WEAR"
                          ? "bg-amber-100 text-amber-800"
                          : "bg-rose-100 text-rose-800"
                      }`}
                    >
                      {rulPrediction?.degradation_stage || "UNAVAILABLE"}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-500 pt-0.5">Physical Fatigue Wear State</p>
                </div>

                <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-1">
                  <span className="text-[10px] font-mono uppercase text-slate-400">Component Health Index</span>
                  <div className="text-2xl font-mono font-bold text-slate-900">
                    {isFiniteNumber(rulPrediction?.health_index) ? `${(rulPrediction.health_index * 100).toFixed(1)}%` : "--%"}
                  </div>
                  <span className="text-[11px] text-slate-500">100% (New) → 0% (End of Life)</span>
                </div>
              </div>

              {/* Degradation Trajectory Chart */}
              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between pb-2 border-b border-slate-100 gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      Run-to-Failure Degradation Trajectory (Synthetic Bearing Degradation Benchmark)
                    </h3>
                    <p className="text-xs text-slate-400">
                      Simulated run-to-failure degradation trajectory calibrated to Rexnord ZA-2115 parameters across 700 operating hours
                    </p>
                  </div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-[10px] font-mono bg-slate-100 px-2 py-0.5 rounded text-slate-600" data-testid="rul-trajectory-count">
                      Held-Out Test Bearing 4 ({rulTrajectory.length} pts)
                    </span>
                    <button
                      type="button"
                      onClick={() => void runRulPrediction()}
                      disabled={rulPredLoading || !canOperate}
                      title={!canOperate ? "Requires OPERATOR role or higher" : "Run live RUL prediction"}
                      className="px-2.5 py-1 bg-indigo-600 hover:bg-indigo-700 text-white rounded text-xs font-medium transition disabled:opacity-50 disabled:cursor-not-allowed"
                    >
                      {rulPredLoading ? "Predicting..." : "Run RUL Prediction"}
                    </button>
                    <button
                      type="button"
                      onClick={handleRefreshRul}
                      disabled={rulTrajectoryLoading}
                      className="px-2.5 py-1 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded text-xs font-medium transition disabled:opacity-50"
                    >
                      {rulTrajectoryLoading ? "Refreshing..." : "Refresh Curve"}
                    </button>
                  </div>
                </div>

                {rulTrajectoryLoading ? (
                  <div className="h-64 flex items-center justify-center text-xs text-slate-500">
                    Loading degradation trajectory...
                  </div>
                ) : rulTrajectory.length === 0 ? (
                  <div className="h-64 flex items-center justify-center text-xs text-slate-400" data-testid="rul-trajectory-empty">
                    No degradation trajectory points available.
                  </div>
                ) : (
                <div className="h-64" data-testid="rul-trajectory-chart">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={rulTrajectory}>
                      <XAxis
                        dataKey="operating_hours"
                        tick={{ fontSize: 10 }}
                        label={{ value: "Operating Hours [h]", position: "insideBottom", offset: -5, fontSize: 10 }}
                      />
                      <YAxis
                        yAxisId="left"
                        tick={{ fontSize: 10 }}
                        label={{ value: "Predicted RUL [h]", angle: -90, position: "insideLeft", fontSize: 10 }}
                      />
                      <YAxis
                        yAxisId="right"
                        orientation="right"
                        tick={{ fontSize: 10 }}
                        label={{ value: "RMS Ratio [x baseline]", angle: 90, position: "insideRight", fontSize: 10 }}
                      />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Line
                        yAxisId="left"
                        type="monotone"
                        dataKey="predicted_rul_hours"
                        stroke="#6366f1"
                        name="Predicted RUL [h]"
                        strokeWidth={2}
                        dot={false}
                      />
                      <Line
                        yAxisId="right"
                        type="monotone"
                        dataKey="rms_progression_ratio"
                        stroke="#f59e0b"
                        name="RMS Growth Ratio"
                        strokeWidth={1.5}
                        dot={false}
                      />
                      <ReferenceLine
                        yAxisId="left"
                        y={50}
                        stroke="#ef4444"
                        strokeDasharray="3 3"
                        label={{ value: "Critical Maintenance Threshold (50h)", fill: "#ef4444", fontSize: 10 }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                )}
              </div>

              {/* Provenance & Rigorous Evaluation Methodology */}
              <div className="p-4 bg-slate-50 border border-slate-200 rounded-xl space-y-2 text-xs text-slate-600">
                <div className="flex items-center gap-1.5 font-bold text-slate-900">
                  <Info className="w-4 h-4 text-indigo-600" />
                  <span>Synthetic Bearing Degradation Benchmark Provenance &amp; Evaluation Integrity:</span>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 font-mono text-[11px] pt-1">
                  <div className="p-2.5 bg-white rounded-lg border border-slate-200">
                    <span className="text-slate-400 block text-[10px] uppercase">Training Protocol</span>
                    <strong className="text-slate-800">Bearing-Disjoint Split (Synthetic Prototype)</strong>
                    <p className="text-slate-500 text-[10px] mt-0.5">Trained on Bearings 1, 2, 3 (2,100 simulated hours; power-law Paris-Erdogan wear)</p>
                  </div>
                  <div className="p-2.5 bg-white rounded-lg border border-slate-200">
                    <span className="text-slate-400 block text-[10px] uppercase">Held-Out Test Bearing 4 MAE</span>
                    <strong className="text-emerald-700">57.84 Hours</strong>
                    <p className="text-slate-500 text-[10px] mt-0.5">Root Mean Squared Error: 82.91 Hours</p>
                  </div>
                  <div className="p-2.5 bg-white rounded-lg border border-slate-200">
                    <span className="text-slate-400 block text-[10px] uppercase">Model Family</span>
                    <strong className="text-slate-800">RandomForestRegressor (100 trees)</strong>
                    <p className="text-slate-500 text-[10px] mt-0.5">Max depth: 12 · Min leaf: 2</p>
                  </div>
                </div>
                <p className="text-[11px] text-slate-500 italic pt-1">
                  Dispersion intervals represent empirical tree prediction distributions (10th–90th Tree Ensemble Dispersion, designated TREE_ENSEMBLE_DISPERSION_UNCALIBRATED across 100 decision trees). This is an uncalibrated heuristic measure of tree ensemble dispersion, NOT a calibrated 80% prediction interval with verified statistical coverage. This model is trained on a simulated phenomenological run-to-failure degradation trajectory calibrated to Rexnord ZA-2115 parameters, not raw NASA IMS sensor files. Operational fatigue wear under dynamic industrial loads may exhibit unmodelled non-linear acceleration.
                </p>
              </div>
            </div>
          )}

          {activeSection === "statistics" && (
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">SciPy Non-Parametric Hypothesis Tests</h3>
                  <p className="text-xs text-slate-500">Mann-Whitney U tests with Benjamini-Hochberg FDR correction (α = 0.05)</p>
                </div>
                {stats && (
                  <span className="text-[10px] font-mono bg-slate-100 px-2 py-0.5 rounded text-slate-600">
                    N = {formatLocaleNumber(stats.sample_size)} observations
                  </span>
                )}
              </div>

              {!stats ? (
                loading ? (
                  <div
                    data-testid="ai4i-statistics-loading"
                    className="py-10 flex flex-col items-center justify-center text-slate-500 text-xs"
                  >
                    <div className="animate-spin rounded-full h-6 w-6 border-b-2 border-indigo-600 mb-2" />
                    <span>Loading statistical hypothesis tests...</span>
                  </div>
                ) : (
                  <div
                    data-testid="ai4i-statistics-unavailable"
                    className="p-6 bg-slate-50 border border-dashed border-slate-200 rounded-lg text-center space-y-1 text-slate-600"
                  >
                    <p className="text-xs font-semibold text-slate-800">
                      Statistical hypothesis test results are currently unavailable.
                    </p>
                    <p className="text-[11px] text-slate-500">
                      The backend statistics payload could not be loaded; model metrics remain accessible above.
                    </p>
                  </div>
                )
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-slate-600 text-[10px] uppercase font-mono border-b border-slate-200">
                      <tr>
                        <th className="py-2.5 px-3">Telemetry Feature</th>
                        <th className="py-2.5 px-3">Median Non-Failure</th>
                        <th className="py-2.5 px-3">Median Failure</th>
                        <th className="py-2.5 px-3">U-Statistic</th>
                        <th className="py-2.5 px-3">Rank-Biserial r</th>
                        <th className="py-2.5 px-3">FDR p-value</th>
                        <th className="py-2.5 px-3 text-right">Significance</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono">
                      {(Array.isArray(stats?.numeric_tests) ? stats.numeric_tests : []).map((test) => (
                        <tr key={test.feature} className="hover:bg-slate-50/80">
                          <td className="py-2 px-3 font-sans font-medium text-slate-800">{test.feature}</td>
                          <td className="py-2 px-3 text-slate-600">{formatFixed(test.median_non_failure, 1)}</td>
                          <td className="py-2 px-3 text-slate-900 font-semibold">{formatFixed(test.median_failure, 1)}</td>
                          <td className="py-2 px-3 text-slate-500">{formatLocaleNumber(test.u_statistic)}</td>
                          <td className="py-2 px-3 text-indigo-600 font-semibold">{formatFixed(test.rank_biserial_r, 3)}</td>
                          <td className="py-2 px-3 text-slate-500">{formatExponential(test.fdr_adjusted_p_value, 2)}</td>
                          <td className="py-2 px-3 text-right">
                            <span className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                              test.is_significant_fdr ? "bg-emerald-100 text-emerald-800" : "bg-slate-100 text-slate-600"
                            }`}>
                              {test.is_significant_fdr ? "SIGNIFICANT" : "NOT SIG"}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* =====================================================================
          CWRU RESEARCH BENCHMARK INTELLIGENCE
      ===================================================================== */}
      {activeTrack === "cwru" && (
        <div className="space-y-6">
          {/* Research Protocol KPI Grid */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-mono uppercase text-slate-500">Protocol A</span>
                <span className="text-[10px] bg-emerald-100 text-emerald-800 px-2 py-0.5 rounded font-mono font-semibold">
                  Accepted Benchmark
                </span>
              </div>
              <h3 className="text-sm font-bold text-slate-900">Recording-Disjoint 4-Class</h3>
              <div className="text-2xl font-mono font-bold text-emerald-600">99.39%</div>
              <div className="text-[11px] text-slate-500 space-y-1">
                <p><strong>Classes:</strong> Normal, Inner Race, Ball, Outer Race (Grouped by <code className="font-mono bg-slate-100 px-1 py-0.5 rounded">recording_id</code>).</p>
                <p>Evaluates generalization across separate recording runs. Does not establish unseen physical bearing generalization.</p>
                <p className="font-mono text-[10px] text-slate-400">Macro-F1: 0.9914 · Brier Score: 0.0125</p>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-mono uppercase text-slate-500">Protocol B</span>
                <span className="text-[10px] bg-amber-100 text-amber-800 px-2 py-0.5 rounded font-mono font-semibold">
                  Research Baseline
                </span>
              </div>
              <h3 className="text-sm font-bold text-slate-900">Specimen-Disjoint 3-Class</h3>
              <div className="text-2xl font-mono font-bold text-amber-600">78.24%</div>
              <div className="text-[11px] text-slate-500 space-y-1">
                <p><strong>Classes:</strong> Inner Race, Ball, Outer Race (Normal excluded; Grouped by <code className="font-mono bg-slate-100 px-1 py-0.5 rounded">derived_specimen_group</code>).</p>
                <p>Evaluates fault diagnosis on held-out physical bearing specimens across 3-fold cross-validation.</p>
                <p className="font-mono text-[10px] text-slate-400">Macro-F1: 0.7780 · Brier Score: 0.7833</p>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-mono uppercase text-slate-500">Protocol C</span>
                <span className="text-[10px] bg-blue-100 text-blue-800 px-2 py-0.5 rounded font-mono font-semibold">
                  Robustness Check
                </span>
              </div>
              <h3 className="text-sm font-bold text-slate-900">Operating-Condition Holdout</h3>
              <div className="text-2xl font-mono font-bold text-blue-600">98.60%</div>
              <div className="text-[11px] text-slate-500 space-y-1">
                <p><strong>Partition:</strong> Train on 0, 1, 2 HP &rarr; Test on unseen 3 HP motor load condition.</p>
                <p>Evaluates transfer across operating conditions; physical bearing specimens overlap across train and test.</p>
                <p className="font-mono text-[10px] text-slate-400">Macro-F1: 0.9800 · Brier Score: 0.0245</p>
              </div>
            </div>
          </div>

          {/* Permutation vs Gini Feature Generalization Analysis */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-8 bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <div className="flex items-center justify-between pb-2 border-b border-slate-100">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">Feature Generalization Analysis</h3>
                  <p className="text-[11px] text-slate-500">Permutation Importance on Specimen-Disjoint Test Split vs In-Sample Gini</p>
                </div>
                <span className="text-[10px] font-mono text-slate-400">16 Features</span>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={cwruImportanceData}>
                    <XAxis dataKey="feature" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Bar dataKey="permutation" name="Permutation Importance (Held-Out Specimen)" fill="#6366f1" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="gini" name="Gini Importance (In-Sample)" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="lg:col-span-4 bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <h3 className="text-sm font-semibold text-slate-900 pb-2 border-b border-slate-100">
                Key Empirical Findings
              </h3>
              <div className="space-y-3 text-xs text-slate-600 leading-relaxed">
                <div className="p-2.5 bg-slate-50 rounded-lg border border-slate-100">
                  <span className="font-semibold text-slate-800 block mb-0.5">Physical Generalization:</span>
                  Envelope powers (BPFO, BPFI, 2BSF) and RMS amplitude generalize across distinct bearing specimens, showing the highest permutation importance on held-out test bearings.
                </div>
                <div className="p-2.5 bg-amber-50 rounded-lg border border-amber-100 text-amber-900">
                  <span className="font-semibold text-amber-800 block mb-0.5">Shape Factor Overfitting:</span>
                  Dimensionless shape and crest factors exhibit high Gini importance during training but collapse to near-zero permutation importance on specimen-disjoint holdouts.
                </div>
                <div className="p-2.5 bg-rose-50 rounded-lg border border-rose-100 text-rose-900">
                  <span className="font-semibold text-rose-800 block mb-0.5">0.014&quot; Attenuation Anomaly:</span>
                  The two 0.014&quot; race flaw recordings (IR_0.014 and OR_0.014) account for 93.5% of non-Ball errors (232 / 248) and 77.9% of all Protocol B classification errors (232 / 298). In these specimens, 100% of windows (116/116 each) default into the low-amplitude Ball class due to severe empirical vibration attenuation on the CWRU test bench.
                </div>
              </div>
            </div>
          </div>

          {/* Cryptographic Artifact Provenance Cards */}
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <div className="flex items-center justify-between pb-2 border-b border-slate-100">
              <h3 className="text-sm font-semibold text-slate-900">Model Artifact Cryptographic Provenance</h3>
              <span className="text-[10px] font-mono text-slate-400">SHA-256 Verifiable</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="p-3.5 bg-slate-50 rounded-lg border border-slate-200 space-y-1.5 font-mono text-xs">
                <span className="font-bold text-slate-800 font-sans block">cwru_bearing_fault_4class_rf_v1</span>
                <div className="text-[11px] text-slate-500 break-all">
                  <span className="text-slate-400 font-sans">Artifact: </span>models/cwru/cwru_bearing_fault_4class_rf_v1.joblib
                </div>
                <div className="text-[11px] text-indigo-700 break-all">
                  <span className="text-slate-400 font-sans">SHA-256: </span>5db430f9c0c4b698f725fc58cfa7c2e5dd4dcfc491e18cf1aa57cc6195ece363
                </div>
                <div className="text-[10px] text-slate-400 font-sans">
                  Status: ACCEPTED RESEARCH BENCHMARK (100 Trees, Max Depth 10)
                </div>
              </div>

              <div className="p-3.5 bg-slate-50 rounded-lg border border-slate-200 space-y-1.5 font-mono text-xs">
                <span className="font-bold text-slate-800 font-sans block">cwru_bearing_fault_3class_rf_v1</span>
                <div className="text-[11px] text-slate-500 break-all">
                  <span className="text-slate-400 font-sans">Artifact: </span>models/cwru/cwru_bearing_fault_3class_rf_v1.joblib
                </div>
                <div className="text-[11px] text-indigo-700 break-all">
                  <span className="text-slate-400 font-sans">SHA-256: </span>7e7e683cec2259d7cdd398e19ff534a5c3bd9086ff487c31dc1cd77526cfab11
                </div>
                <div className="text-[10px] text-slate-400 font-sans">
                  Status: ACCEPTED RESEARCH BENCHMARK (Normal Class Excluded)
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
