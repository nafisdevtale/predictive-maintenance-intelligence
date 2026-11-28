import React from "react";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { AUTH_STORAGE_KEY, AuthProvider } from "@/context/AuthContext";
import {
  setAuthToken,
  type MetricsResponse,
  type OverviewResponse,
  type StatisticsResponse,
} from "@/lib/api";
import { IntelligenceView } from "../IntelligenceView";
import Home from "@/app/page";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const REAL_SHAPE_METRICS: MetricsResponse = {
  dataset_split: {
    n_train: 8000,
    n_test: 2000,
    train_failures: 271,
    test_failures: 68,
    train_failure_rate_pct: 3.388,
    test_failure_rate_pct: 3.4,
  },
  metadata: {
    selected_model: "Random Forest",
    selected_threshold: 0.31,
    threshold_selection_method: "F2-score maximization on 5-fold out-of-fold training probabilities",
    training_sample_count: 8000,
    test_sample_count: 2000,
    features: [
      "Type",
      "Air temperature [K]",
      "Process temperature [K]",
      "Rotational speed [rpm]",
      "Torque [Nm]",
      "Tool wear [min]",
    ],
  },
  out_of_fold_validation_results: {
    logistic_regression: {
      default_threshold_0_5: {
        threshold: 0.5,
        average_precision_pr_auc: 0.4782,
        roc_auc: 0.9187,
        precision: 0.1642,
        recall: 0.8229,
        f1_score: 0.2738,
        f2_score: 0.4566,
      },
      f2_optimal_threshold: {
        optimal_threshold: 0.81,
        optimal_threshold_metrics: {
          threshold: 0.81,
          average_precision_pr_auc: 0.4782,
          roc_auc: 0.9187,
          precision: 0.355,
          recall: 0.6052,
          f1_score: 0.4475,
          f2_score: 0.5304,
        },
      },
    },
    random_forest: {
      default_threshold_0_5: {
        threshold: 0.5,
        average_precision_pr_auc: 0.8112,
        roc_auc: 0.9615,
        precision: 0.781,
        recall: 0.7232,
        f1_score: 0.751,
        f2_score: 0.734,
      },
      f2_optimal_threshold: {
        optimal_threshold: 0.31,
        optimal_threshold_metrics: {
          threshold: 0.31,
          average_precision_pr_auc: 0.8112,
          roc_auc: 0.9615,
          precision: 0.614,
          recall: 0.8303,
          f1_score: 0.706,
          f2_score: 0.7756,
        },
      },
    },
  },
  held_out_test_results: {
    logistic_regression: {
      default_threshold_0_5: {
        threshold: 0.5,
        average_precision_pr_auc: 0.4659,
        roc_auc: 0.934,
        precision: 0.181,
        recall: 0.8529,
        f1_score: 0.2987,
        f2_score: 0.4932,
      },
      training_selected_threshold: {
        threshold: 0.81,
        average_precision_pr_auc: 0.4659,
        roc_auc: 0.934,
        precision: 0.4128,
        recall: 0.6618,
        f1_score: 0.5085,
        f2_score: 0.5906,
      },
    },
    random_forest: {
      default_threshold_0_5: {
        threshold: 0.5,
        average_precision_pr_auc: 0.8687,
        roc_auc: 0.9684,
        precision: 0.7931,
        recall: 0.6765,
        f1_score: 0.7302,
        f2_score: 0.697,
      },
      training_selected_threshold: {
        threshold: 0.31,
        average_precision_pr_auc: 0.8687,
        roc_auc: 0.9684,
        precision: 0.6556,
        recall: 0.8676,
        f1_score: 0.7468,
        f2_score: 0.8149,
      },
    },
  },
  feature_importance_rf: { "Torque [Nm]": 0.2029 },
  feature_coefficients_lr: { "Torque [Nm]": 6.8557 },
};

const REAL_SHAPE_STATS: StatisticsResponse = {
  sample_size: 10000,
  alpha_threshold: 0.05,
  multiple_testing_correction: "Benjamini-Hochberg (FDR)",
  numeric_tests: [
    {
      feature: "Torque [Nm]",
      n_non_failure: 9661,
      n_failure: 339,
      median_non_failure: 39.9,
      iqr_non_failure: 13.2,
      median_failure: 53.7,
      iqr_failure: 15.25,
      median_difference: 13.8,
      u_statistic: 2522586.0,
      raw_p_value: 2.26e-64,
      fdr_adjusted_p_value: 1.58e-63,
      rank_biserial_r: 0.5405,
      is_significant_fdr: true,
    },
  ],
  categorical_test: {
    status: "VALID",
    contingency_table: {},
    breakdown_by_type: {},
    chi2_statistic: 13.7517,
    degrees_of_freedom: 2,
    p_value: 0.00103,
    is_significant: true,
    cramers_v: 0.0371,
    assumptions: {
      min_expected_frequency: 34.002,
      pct_expected_under_5: 0.0,
      assumptions_met: true,
    },
  },
  interpretations: {
    dataset_nature: "Synthetic UCI AI4I 2020 benchmark.",
    causality_caveat: "Associations are observational.",
    fdr_correction_summary: "All numeric features remained significant after FDR correction.",
    strongest_numeric_association: {
      feature: "Torque [Nm]",
      rank_biserial_r: 0.5405,
      median_failure: 53.7,
      median_non_failure: 39.9,
    },
    machine_type_association: {
      chi2_stat: 13.7517,
      p_value: 0.00103,
      cramers_v: 0.0371,
      is_significant: true,
      interpretation: "Weak association.",
    },
  },
};

const SAMPLE_OVERVIEW: OverviewResponse = {
  dataset_name: "AI4I 2020",
  doi: "10.24432/C5HS5C",
  license: "CC BY 4.0",
  total_observations: 10000,
  class_distribution: { normal_count: 9661, failure_count: 339, failure_rate_pct: 3.39 },
  quality_variants: {
    "L (Low)": { count: 6000, pct: 60 },
    "M (Medium)": { count: 2997, pct: 29.97 },
    "H (High)": { count: 1003, pct: 10.03 },
  },
  sensor_specifications: {},
  selected_model: {
    model_name: "Random Forest",
    decision_threshold: 0.31,
    selection_criterion: "F2",
    feature_count: 6,
    features: [],
  },
  synthetic_benchmark_notice: "Synthetic benchmark notice",
};

describe("IntelligenceView AI4I regression & safe numeric formatting", () => {
  const originalFetch = global.fetch;
  const originalResizeObserver = global.ResizeObserver;

  beforeEach(() => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "test_viewer_token");
    setAuthToken("test_viewer_token");
    vi.restoreAllMocks();
    global.ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    };
  });

  afterEach(() => {
    global.fetch = originalFetch;
    global.ResizeObserver = originalResizeObserver;
    window.sessionStorage.clear();
    setAuthToken(null);
  });

  it("1. Renders canonical AI4I /api/model/metrics shape (average_precision_pr_auc) without crashing", async () => {
    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u1", username: "viewer", role: "VIEWER" });
      }
      return jsonResponse({});
    });

    render(
      <AuthProvider>
        <IntelligenceView metrics={REAL_SHAPE_METRICS} stats={REAL_SHAPE_STATS} loading={false} activeTrack="ai4i" />
      </AuthProvider>
    );

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText(/delivering superior PR-AUC \(0\.869 vs 0\.466\)/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /F2-Optimal Threshold \(0\.31\)/i })).toBeInTheDocument();
    expect(screen.getByText("86.8%")).toBeInTheDocument();
    expect(screen.getByText("65.6%")).toBeInTheDocument();
    expect(screen.getByText("0.9684")).toBeInTheDocument();

    // Switch cutoff and partition controls
    fireEvent.click(screen.getByRole("button", { name: /Default Cutoff \(0\.50\)/i }));
    expect(screen.getByText("67.7%")).toBeInTheDocument();
    expect(screen.getByText("79.3%")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /5-Fold Out-of-Fold \(N=8,000\)/i }));
    expect(screen.getByText(/delivering superior PR-AUC \(0\.811 vs 0\.478\)/i)).toBeInTheDocument();
    expect(screen.getByText("72.3%")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /F2-Optimal Threshold \(0\.31\)/i }));
    expect(screen.getByText("83.0%")).toBeInTheDocument();
    expect(screen.getByText("0.9615")).toBeInTheDocument();

    // Open Statistical Validation section too
    fireEvent.click(screen.getByRole("button", { name: /Statistical Hypothesis Tests/i }));
    expect(screen.getByText("Torque [Nm]")).toBeInTheDocument();
    expect(screen.getByText("39.9")).toBeInTheDocument();
    expect(screen.getByText("53.7")).toBeInTheDocument();
    expect(screen.getByText("0.540")).toBeInTheDocument();
  });

  it("2. Preserves valid numeric 0 across model metrics, RUL cards, and statistics table", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "test_op_token");
    setAuthToken("test_op_token");

    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u2", username: "op", role: "OPERATOR" });
      }
      if (target.includes("/api/v2/rul/trajectory/PUMP-01")) {
        return jsonResponse({ trajectory: [] });
      }
      if (target.endsWith("/api/v2/rul/predict")) {
        return jsonResponse({
          predicted_rul_hours: 0,
          prediction_interval_hours: [0, 0],
          degradation_stage: "FAILURE_IMMINENT",
          health_index: 0,
        });
      }
      return jsonResponse({});
    });

    const zeroBucket = {
      threshold: 0,
      average_precision_pr_auc: 0,
      roc_auc: 0,
      precision: 0,
      recall: 0,
      f1_score: 0,
      f2_score: 0,
    };

    const zeroMetrics: MetricsResponse = {
      ...REAL_SHAPE_METRICS,
      metadata: {
        ...REAL_SHAPE_METRICS.metadata,
        selected_threshold: 0,
      },
      held_out_test_results: {
        random_forest: {
          default_threshold_0_5: zeroBucket,
          training_selected_threshold: zeroBucket,
        },
        logistic_regression: {
          default_threshold_0_5: zeroBucket,
          training_selected_threshold: zeroBucket,
        },
      },
    };

    const zeroStats: StatisticsResponse = {
      ...REAL_SHAPE_STATS,
      numeric_tests: [
        {
          feature: "Zero Sensor [unit]",
          n_non_failure: 10,
          n_failure: 5,
          median_non_failure: 0,
          iqr_non_failure: 0,
          median_failure: 0,
          iqr_failure: 0,
          median_difference: 0,
          u_statistic: 0,
          raw_p_value: 0,
          fdr_adjusted_p_value: 0,
          rank_biserial_r: 0,
          is_significant_fdr: false,
        },
      ],
    };

    render(
      <AuthProvider>
        <IntelligenceView metrics={zeroMetrics} stats={zeroStats} loading={false} activeTrack="ai4i" />
      </AuthProvider>
    );

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /F2-Optimal Threshold \(0\.00\)/i })).toBeInTheDocument();
    expect(screen.getByText(/delivering superior PR-AUC \(0\.000 vs 0\.000\)/i)).toBeInTheDocument();
    expect(screen.getByText("0.00")).toBeInTheDocument();
    expect(screen.getAllByText("0.0%").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("0.0000")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Statistical Hypothesis Tests/i }));
    expect(screen.getByText("0.000")).toBeInTheDocument();
    expect(screen.getByText("0.00e+0")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Remaining Useful Life/i }));
    await waitFor(() => {
      expect(screen.getByTestId("rul-predicted-hours")).toHaveTextContent("0.0 hrs");
    });
    expect(screen.getByText("0 - 0 hrs")).toBeInTheDocument();
    expect(screen.getByText("0.0%")).toBeInTheDocument();
  });

  it("3. Missing model buckets produce a visible contract warning, withhold Production Choice, and preserve independent tabs", async () => {
    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u1", username: "viewer", role: "VIEWER" });
      }
      return jsonResponse({});
    });

    const missingBucketsMetrics = {
      ...REAL_SHAPE_METRICS,
      out_of_fold_validation_results: {},
      held_out_test_results: {
        random_forest: REAL_SHAPE_METRICS.held_out_test_results.random_forest,
      },
    } as unknown as MetricsResponse;

    render(
      <AuthProvider>
        <IntelligenceView metrics={missingBucketsMetrics} stats={REAL_SHAPE_STATS} loading={false} activeTrack="ai4i" />
      </AuthProvider>
    );

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(/AI4I Evaluation Metrics Contract Incomplete or Malformed/i);
    expect(screen.getByTestId("ai4i-comparison-unavailable")).toBeInTheDocument();
    expect(screen.getByTestId("ai4i-production-choice-unavailable")).toBeInTheDocument();
    expect(screen.queryByText(/Production Choice: Random Forest/i)).not.toBeInTheDocument();

    // Independent statistics section still renders safely
    fireEvent.click(screen.getByRole("button", { name: /Statistical Hypothesis Tests/i }));
    expect(screen.getByText("Torque [Nm]")).toBeInTheDocument();
    expect(screen.getByText("0.540")).toBeInTheDocument();
  });

  it("4. Missing canonical core metrics or legacy-only aliases produce a visible contract warning and reject legacy fallback", () => {
    const legacyOnlyMetrics = {
      ...REAL_SHAPE_METRICS,
      held_out_test_results: {
        ...REAL_SHAPE_METRICS.held_out_test_results,
        random_forest: {
          ...REAL_SHAPE_METRICS.held_out_test_results.random_forest,
          training_selected_threshold: {
            threshold: 0.31,
            pr_auc: 0.8687,
            roc_auc: 0.9684,
            precision: 0.6556,
            recall: 0.8676,
            f1: 0.7468,
            f2: 0.8149,
          },
        },
      },
    } as unknown as MetricsResponse;

    render(
      <AuthProvider>
        <IntelligenceView metrics={legacyOnlyMetrics} stats={REAL_SHAPE_STATS} loading={false} activeTrack="ai4i" />
      </AuthProvider>
    );

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(/AI4I Evaluation Metrics Contract Incomplete or Malformed/i);
    expect(alert).toHaveTextContent(/average_precision_pr_auc is missing or non-finite/i);
    expect(screen.queryByText(/Production Choice: Random Forest/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/0\.869/)).not.toBeInTheDocument();
  });

  it("5. Rejects null, NaN, Infinity, and non-numeric core metric values without substituting zeros or showing Production Choice", () => {
    const invalidCoreMetrics = {
      ...REAL_SHAPE_METRICS,
      metadata: {
        ...REAL_SHAPE_METRICS.metadata,
        selected_threshold: Number.NaN,
      },
      held_out_test_results: {
        ...REAL_SHAPE_METRICS.held_out_test_results,
        random_forest: {
          ...REAL_SHAPE_METRICS.held_out_test_results.random_forest,
          training_selected_threshold: {
            threshold: 0.31,
            average_precision_pr_auc: "0.8687",
            roc_auc: Number.POSITIVE_INFINITY,
            precision: null,
            recall: Number.NaN,
            f1_score: 0.7468,
            f2_score: undefined,
          },
        },
      },
    } as unknown as MetricsResponse;

    render(
      <AuthProvider>
        <IntelligenceView metrics={invalidCoreMetrics} stats={REAL_SHAPE_STATS} loading={false} activeTrack="ai4i" />
      </AuthProvider>
    );

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(/AI4I Evaluation Metrics Contract Incomplete or Malformed/i);
    expect(screen.getByTestId("ai4i-production-choice-unavailable")).toBeInTheDocument();
    expect(screen.queryByText(/Production Choice: Random Forest/i)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /F2-Optimal Threshold \(—\)/i })).toBeInTheDocument();
    expect(screen.getAllByText("—").length).toBeGreaterThanOrEqual(4);
    expect(document.body.textContent).not.toContain("NaN");
  });

  it("6. Optional RUL and statistical placeholders render safely without triggering a false AI4I contract warning", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "test_op_token");
    setAuthToken("test_op_token");

    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u2", username: "op", role: "OPERATOR" });
      }
      if (target.includes("/api/v2/rul/trajectory/PUMP-01")) {
        return jsonResponse({ trajectory: [] });
      }
      if (target.endsWith("/api/v2/rul/predict")) {
        return jsonResponse({
          predicted_rul_hours: null,
          prediction_interval_hours: [null, undefined],
          degradation_stage: "UNKNOWN",
          health_index: "NaN",
        });
      }
      return jsonResponse({});
    });

    const partialOptionalStats = {
      ...REAL_SHAPE_STATS,
      numeric_tests: [
        {
          feature: "Optional Sensor",
          n_non_failure: 1,
          n_failure: 1,
          median_non_failure: undefined,
          iqr_non_failure: 0,
          median_failure: Number.NaN,
          iqr_failure: 0,
          median_difference: 0,
          u_statistic: null,
          raw_p_value: 0,
          fdr_adjusted_p_value: Number.POSITIVE_INFINITY,
          rank_biserial_r: undefined,
          is_significant_fdr: false,
        },
      ],
    } as unknown as StatisticsResponse;

    render(
      <AuthProvider>
        <IntelligenceView metrics={REAL_SHAPE_METRICS} stats={partialOptionalStats} loading={false} activeTrack="ai4i" />
      </AuthProvider>
    );

    expect(screen.queryByTestId("ai4i-metrics-contract-alert")).not.toBeInTheDocument();
    expect(screen.getByText(/Production Choice: Random Forest/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Statistical Hypothesis Tests/i }));
    expect(screen.getByText("Optional Sensor")).toBeInTheDocument();
    expect(screen.getAllByText("—").length).toBeGreaterThanOrEqual(5);

    fireEvent.click(screen.getByRole("button", { name: /Remaining Useful Life/i }));
    await waitFor(() => {
      expect(screen.getByTestId("rul-degradation-stage")).toHaveTextContent("UNKNOWN");
    });
    expect(screen.getByTestId("rul-predicted-hours")).toHaveTextContent("-- hrs");
    expect(screen.getByText("--%")).toBeInTheDocument();
    expect(screen.queryByTestId("ai4i-metrics-contract-alert")).not.toBeInTheDocument();
  });

  it("7. Renders loading, unavailable, and CWRU tracks cleanly", () => {
    const { rerender } = render(
      <AuthProvider>
        <IntelligenceView metrics={null} stats={null} loading={true} activeTrack="ai4i" />
      </AuthProvider>
    );
    expect(screen.getByText(/Loading intelligence metrics and statistical models/i)).toBeInTheDocument();

    rerender(
      <AuthProvider>
        <IntelligenceView metrics={null} stats={null} loading={false} activeTrack="ai4i" />
      </AuthProvider>
    );
    expect(screen.getByText(/Intelligence data currently unavailable/i)).toBeInTheDocument();

    rerender(
      <AuthProvider>
        <IntelligenceView metrics={REAL_SHAPE_METRICS} stats={REAL_SHAPE_STATS} loading={false} activeTrack="cwru" />
      </AuthProvider>
    );
    expect(screen.getByText(/Recording-Disjoint 4-Class/i)).toBeInTheDocument();
  });

  it("8. Selecting AI4I Machine Failure and opening Intelligence via Home renders cleanly with backend schema", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "test_viewer_token");
    setAuthToken("test_viewer_token");

    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u1", username: "viewer", role: "VIEWER" });
      }
      if (target.endsWith("/health")) {
        return jsonResponse({ status: "healthy", model_ready: true, model_name: "Random Forest", version: "2.0" });
      }
      if (target.endsWith("/api/overview")) return jsonResponse(SAMPLE_OVERVIEW);
      if (target.endsWith("/api/model/metrics")) return jsonResponse(REAL_SHAPE_METRICS);
      if (target.endsWith("/api/statistics")) return jsonResponse(REAL_SHAPE_STATS);
      if (target.endsWith("/api/v2/config")) {
        return jsonResponse({ research_gating: { cwru_research_enabled: false } });
      }
      return jsonResponse({});
    });

    render(
      <AuthProvider>
        <Home />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("user-nav")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /AI4I Machine Failure/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Intelligence$/i }));

    await waitFor(() => {
      expect(screen.getByText(/delivering superior PR-AUC \(0\.869 vs 0\.466\)/i)).toBeInTheDocument();
    });
  });

  it("9. Preserves AI4I contract warning when metrics are malformed and stats is null (loading=false)", () => {
    const malformedMetrics = {
      ...REAL_SHAPE_METRICS,
      held_out_test_results: {},
    } as unknown as MetricsResponse;

    render(
      <AuthProvider>
        <IntelligenceView metrics={malformedMetrics} stats={null} loading={false} activeTrack="ai4i" />
      </AuthProvider>
    );

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(/AI4I Evaluation Metrics Contract Incomplete or Malformed/i);
    expect(screen.getByTestId("ai4i-comparison-unavailable")).toBeInTheDocument();
    expect(screen.getByTestId("ai4i-production-choice-unavailable")).toBeInTheDocument();
    expect(screen.queryByText(/Production Choice: Random Forest/i)).not.toBeInTheDocument();
  });

  it("10. Preserves AI4I contract warning when metrics are malformed and stats is null while loading=true", () => {
    const malformedMetrics = {
      ...REAL_SHAPE_METRICS,
      out_of_fold_validation_results: {},
    } as unknown as MetricsResponse;

    render(
      <AuthProvider>
        <IntelligenceView metrics={malformedMetrics} stats={null} loading={true} activeTrack="ai4i" />
      </AuthProvider>
    );

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(/AI4I Evaluation Metrics Contract Incomplete or Malformed/i);
    expect(screen.getByTestId("ai4i-loading-indicator")).toBeInTheDocument();
    expect(screen.queryByText(/Production Choice: Random Forest/i)).not.toBeInTheDocument();
  });

  it("11. Preserves AI4I contract warning when metrics are malformed and valid stats are present while loading=true", () => {
    const malformedMetrics = {
      ...REAL_SHAPE_METRICS,
      held_out_test_results: {
        ...REAL_SHAPE_METRICS.held_out_test_results,
        random_forest: {
          ...REAL_SHAPE_METRICS.held_out_test_results.random_forest,
          training_selected_threshold: {
            ...REAL_SHAPE_METRICS.held_out_test_results.random_forest.training_selected_threshold,
            average_precision_pr_auc: Number.NaN,
          },
        },
      },
    } as unknown as MetricsResponse;

    render(
      <AuthProvider>
        <IntelligenceView metrics={malformedMetrics} stats={REAL_SHAPE_STATS} loading={true} activeTrack="ai4i" />
      </AuthProvider>
    );

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(/AI4I Evaluation Metrics Contract Incomplete or Malformed/i);
    expect(screen.getByTestId("ai4i-loading-indicator")).toBeInTheDocument();
    expect(screen.queryByText(/Production Choice: Random Forest/i)).not.toBeInTheDocument();
  });

  it("12. Renders AI4I models cleanly and shows statistics unavailable state when valid metrics are present but stats is null", () => {
    render(
      <AuthProvider>
        <IntelligenceView metrics={REAL_SHAPE_METRICS} stats={null} loading={false} activeTrack="ai4i" />
      </AuthProvider>
    );

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText(/Production Choice: Random Forest/i)).toBeInTheDocument();
    expect(screen.getByText(/delivering superior PR-AUC \(0\.869 vs 0\.466\)/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Statistical Hypothesis Tests/i }));
    expect(screen.getByTestId("ai4i-statistics-unavailable")).toHaveTextContent(
      /Statistical hypothesis test results are currently unavailable/i
    );
  });
});
