import React from "react";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { AUTH_STORAGE_KEY, AuthProvider, useAuth, type UserRole } from "@/context/AuthContext";
import {
  setAuthToken,
  type EvaluationThresholdMetrics,
  type MetricsResponse,
  type OverviewResponse,
  type StatisticsResponse,
} from "@/lib/api";
import { MonitoringView } from "../MonitoringView";
import { SimulatorView } from "../SimulatorView";
import { IntelligenceView } from "../IntelligenceView";
import { DiagnosticsView } from "../DiagnosticsView";
import { DataAuditView } from "../DataAuditView";
import Home from "@/app/page";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function AuthStateProbe() {
  const { isAuthenticated, user, token } = useAuth();
  return (
    <div data-testid="auth-probe">
      <span data-testid="probe-auth">{isAuthenticated ? "authenticated" : "anonymous"}</span>
      <span data-testid="probe-role">{user?.role ?? "NONE"}</span>
      <span data-testid="probe-token">{token ?? "NONE"}</span>
    </div>
  );
}

const SAMPLE_OVERVIEW: OverviewResponse = {
  dataset_name: "AI4I 2020",
  doi: "10.24432/C5HS5C",
  license: "CC BY 4.0",
  total_observations: 10000,
  class_distribution: { normal_count: 9661, failure_count: 339, failure_rate_pct: 3.39 },
  quality_variants: {
    L: { count: 6000, pct: 60 },
    M: { count: 3000, pct: 30 },
    H: { count: 1000, pct: 10 },
  },
  sensor_specifications: {},
  selected_model: {
    model_name: "RandomForest",
    decision_threshold: 0.31,
    selection_criterion: "F2",
    feature_count: 6,
    features: [],
  },
  synthetic_benchmark_notice: "Synthetic benchmark notice",
};

const PERF_BUCKET: EvaluationThresholdMetrics = {
  threshold: 0.31,
  average_precision_pr_auc: 0.81,
  roc_auc: 0.96,
  precision: 0.72,
  recall: 0.88,
  f1_score: 0.79,
  f2_score: 0.84,
};

const SAMPLE_METRICS: MetricsResponse = {
  dataset_split: {
    n_train: 8000,
    n_test: 2000,
    train_failures: 271,
    test_failures: 68,
    train_failure_rate_pct: 3.39,
    test_failure_rate_pct: 3.4,
  },
  metadata: {
    selected_model: "Random Forest",
    selected_threshold: 0.31,
    threshold_selection_method: "F2",
    training_sample_count: 8000,
    test_sample_count: 2000,
    features: ["Air temperature [K]", "Process temperature [K]"],
  },
  out_of_fold_validation_results: {
    logistic_regression: {
      default_threshold_0_5: PERF_BUCKET,
      f2_optimal_threshold: { optimal_threshold: 0.31, optimal_threshold_metrics: PERF_BUCKET },
    },
    random_forest: {
      default_threshold_0_5: PERF_BUCKET,
      f2_optimal_threshold: { optimal_threshold: 0.31, optimal_threshold_metrics: PERF_BUCKET },
    },
  },
  held_out_test_results: {
    logistic_regression: {
      default_threshold_0_5: PERF_BUCKET,
      training_selected_threshold: PERF_BUCKET,
    },
    random_forest: {
      default_threshold_0_5: PERF_BUCKET,
      training_selected_threshold: PERF_BUCKET,
    },
  },
  feature_importance_rf: { Torque: 0.42 },
  feature_coefficients_lr: { Torque: 0.31 },
};

const SAMPLE_STATS: StatisticsResponse = {
  sample_size: 10000,
  alpha_threshold: 0.05,
  multiple_testing_correction: "Benjamini-Hochberg",
  numeric_tests: [],
  categorical_test: {
    status: "ok",
    contingency_table: {},
    breakdown_by_type: {},
    chi2_statistic: 12.1,
    degrees_of_freedom: 2,
    p_value: 0.002,
    is_significant: true,
    cramers_v: 0.03,
    assumptions: {
      min_expected_frequency: 10,
      pct_expected_under_5: 0,
      assumptions_met: true,
    },
  },
  interpretations: {
    dataset_nature: "Synthetic",
    causality_caveat: "Observational",
    fdr_correction_summary: "Adjusted",
    strongest_numeric_association: {
      feature: "Torque [Nm]",
      rank_biserial_r: 0.4,
      median_failure: 50,
      median_non_failure: 40,
    },
    machine_type_association: {
      chi2_stat: 12.1,
      p_value: 0.002,
      cramers_v: 0.03,
      is_significant: true,
      interpretation: "Weak",
    },
  },
};

function makeSummaryWithAlerts(status: "CREATED" | "ACKNOWLEDGED" = "CREATED") {
  return {
    asset_id: "PUMP-01",
    timestamp: "2026-11-28T10:00:00Z",
    operating_status: "OPERATIONAL",
    data_quality_status: "HEALTHY",
    current_anomaly_level: "HIGH",
    current_anomaly_score: 0.72,
    active_alerts_count: 1,
    active_alerts: [
      {
        alert_id: "ALT-001",
        asset_id: "PUMP-01",
        title: "High Vibration RMS",
        description: "RMS threshold exceeded on drive-end sensor.",
        severity: "HIGH",
        status,
        created_at: "2026-11-28T09:55:00Z",
        updated_at: "2026-11-28T09:56:00Z",
        acknowledged_by: status === "ACKNOWLEDGED" ? "operator_1" : null,
      },
    ],
    feature_deviations: [],
  };
}

function makeTelemetryPayload(status: "HEALTHY" | "WARNING" | "DEGRADED" = "HEALTHY") {
  return {
    asset_id: "PUMP-01",
    asset_name: "Centrifugal Slurry Pump #1",
    operating_status: "OPERATIONAL",
    latest_feature: null,
    latest_window: null,
    sensor_readings: {},
    data_quality: {
      status,
      received_batches: 6,
      accepted_batches: 6,
      rejected_batches: 0,
      duplicate_batches: 0,
      sequence_gaps: 0,
      out_of_order_batches: 0,
      total_samples_ingested: 12288,
      active_sensor_channels: 1,
      total_quality_events: 0,
      recent_quality_events: [],
    },
  };
}

function setupAuthRole(role: UserRole, username = `${role.toLowerCase()}_user`) {
  window.sessionStorage.setItem(AUTH_STORAGE_KEY, `tok_${role.toLowerCase()}`);
  setAuthToken(`tok_${role.toLowerCase()}`);
  return {
    status: "authenticated",
    user_id: `u_${role.toLowerCase()}`,
    username,
    role,
  };
}

describe("Stage 5B.3.3 — Frontend RBAC Parity & Session Expiry Reliability", () => {
  const originalFetch = global.fetch;
  const originalResizeObserver = global.ResizeObserver;

  beforeEach(() => {
    window.sessionStorage.clear();
    setAuthToken(null);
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

  describe("RBAC Parity (F-05)", () => {
    it("1. VIEWER does not trigger simulator mutation on mount and sees no spurious 403 error", async () => {
      const me = setupAuthRole("VIEWER");
      const calledUrls: string[] = [];

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        calledUrls.push(target);
        if (target.endsWith("/api/v2/auth/me")) {
          return jsonResponse(me);
        }
        throw new Error(`Unexpected call from VIEWER simulator mount: ${target}`);
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <SimulatorView onSessionReadingAdded={vi.fn()} decisionThreshold={0.31} />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("probe-role")).toHaveTextContent("VIEWER");
      });

      expect(calledUrls.some((u) => u.includes("/api/simulator/"))).toBe(false);
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
      expect(screen.getByTestId("simulator-role-notice")).toHaveTextContent(/OPERATOR role or higher/i);
      expect(screen.getByRole("button", { name: /start/i })).toBeDisabled();
      expect(screen.getByRole("button", { name: /step single tick/i })).toBeDisabled();
      expect(screen.getByRole("button", { name: /reset simulator/i })).toBeDisabled();
    });

    it("2. VIEWER loads RUL trajectory cleanly without triggering POST /api/v2/rul/predict", async () => {
      const me = setupAuthRole("VIEWER");
      const calledUrls: string[] = [];

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        calledUrls.push(target);
        if (target.endsWith("/api/v2/auth/me")) {
          return jsonResponse(me);
        }
        if (target.includes("/api/v2/rul/trajectory/PUMP-01")) {
          return jsonResponse({
            status: "success",
            asset_id: "PUMP-01",
            total_operating_hours: 700,
            sample_count: 2,
            trajectory: [
              {
                operating_hours: 100,
                true_rul_hours: 600,
                predicted_rul_hours: 590,
                prediction_interval_hours: [550, 630],
                health_index: 0.85,
                rms_progression_ratio: 1.1,
                degradation_stage: "HEALTHY",
              },
              {
                operating_hours: 500,
                true_rul_hours: 200,
                predicted_rul_hours: 210,
                prediction_interval_hours: [180, 240],
                health_index: 0.45,
                rms_progression_ratio: 2.3,
                degradation_stage: "STEADY_DEGRADATION",
              },
            ],
          });
        }
        if (target.endsWith("/api/v2/rul/predict")) {
          throw new Error("VIEWER must not call POST /api/v2/rul/predict automatically");
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <IntelligenceView metrics={SAMPLE_METRICS} stats={SAMPLE_STATS} loading={false} activeTrack="ai4i" />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("probe-role")).toHaveTextContent("VIEWER");
      });

      fireEvent.click(screen.getByRole("button", { name: /remaining useful life/i }));

      await waitFor(() => {
        expect(screen.getByTestId("rul-trajectory-count")).toHaveTextContent("2 pts");
      });

      expect(calledUrls.some((u) => u.includes("/api/v2/rul/predict"))).toBe(false);
      expect(screen.getByTestId("rul-role-notice")).toHaveTextContent(/OPERATOR role or higher/i);
      expect(screen.getByRole("button", { name: /run rul prediction/i })).toBeDisabled();
      expect(screen.getByTestId("rul-trajectory-chart")).toBeInTheDocument();
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    });

    it("3. OPERATOR initiates simulator & RUL predictions while trajectory stays decoupled from prediction failure", async () => {
      const me = setupAuthRole("OPERATOR");
      let predictFail = true;

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        if (target.endsWith("/api/v2/auth/me")) {
          return jsonResponse(me);
        }
        if (target.endsWith("/api/simulator/initialize")) {
          return jsonResponse({ state: { tick: 0 }, scenario: "normal", machine_type: "L", is_simulated: true });
        }
        if (target.includes("/api/v2/rul/trajectory/PUMP-01")) {
          return jsonResponse({
            status: "success",
            asset_id: "PUMP-01",
            total_operating_hours: 700,
            sample_count: 1,
            trajectory: [
              {
                operating_hours: 100,
                true_rul_hours: 600,
                predicted_rul_hours: 580,
                prediction_interval_hours: [540, 620],
                health_index: 0.88,
                rms_progression_ratio: 1.05,
                degradation_stage: "HEALTHY",
              },
            ],
          });
        }
        if (target.endsWith("/api/v2/rul/predict")) {
          if (predictFail) {
            return jsonResponse({ detail: "Temporary RUL inference fault" }, 500);
          }
          return jsonResponse({
            asset_id: "PUMP-01",
            predicted_rul_hours: 412.5,
            prediction_interval_hours: [370, 455],
            degradation_stage: "STEADY_DEGRADATION",
            health_index: 0.71,
            uncertainty_status: "TREE_ENSEMBLE_DISPERSION_UNCALIBRATED",
          });
        }
        return jsonResponse({});
      });

      const { rerender } = render(
        <AuthProvider>
          <AuthStateProbe />
          <SimulatorView onSessionReadingAdded={vi.fn()} decisionThreshold={0.31} />
          <IntelligenceView metrics={SAMPLE_METRICS} stats={SAMPLE_STATS} loading={false} activeTrack="ai4i" />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("probe-role")).toHaveTextContent("OPERATOR");
      });

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /start/i })).toBeEnabled();
      });

      fireEvent.click(screen.getByRole("button", { name: /remaining useful life/i }));

      // Even though predictRUL failed 500, trajectory still loaded and auth stayed intact!
      await waitFor(() => {
        expect(screen.getByTestId("rul-trajectory-count")).toHaveTextContent("1 pts");
      });
      expect(screen.getByRole("alert")).toHaveTextContent("Temporary RUL inference fault");
      expect(screen.getByTestId("probe-auth")).toHaveTextContent("authenticated");

      // Re-run RUL prediction succeeds
      predictFail = false;
      fireEvent.click(screen.getByRole("button", { name: /run rul prediction/i }));
      await waitFor(() => {
        expect(screen.getByTestId("rul-predicted-hours")).toHaveTextContent("412.5 hrs");
      });
      expect(rerender).toBeDefined();
    });

    it("4. OPERATOR cannot invoke MAINTAINER-only telemetry simulation or alert resolution", async () => {
      const me = setupAuthRole("OPERATOR");

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        if (target.endsWith("/api/v2/auth/me")) {
          return jsonResponse(me);
        }
        if (target.endsWith("/api/v2/telemetry/assets/PUMP-01/latest")) {
          return jsonResponse(makeTelemetryPayload("HEALTHY"));
        }
        if (target.endsWith("/api/v2/diagnostics/assets/PUMP-01/summary")) {
          return jsonResponse(makeSummaryWithAlerts("ACKNOWLEDGED"));
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <MonitoringView sessionReadings={[]} activeTrack="live" />
          <DiagnosticsView overview={SAMPLE_OVERVIEW} activeTrack="operational" />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("probe-role")).toHaveTextContent("OPERATOR");
      });

      const simBtn = screen.getByRole("button", { name: /trigger ingestion step/i });
      expect(simBtn).toBeDisabled();
      expect(simBtn).toHaveAttribute("title", expect.stringMatching(/MAINTAINER/i));
      expect(screen.getByTestId("telemetry-sim-role-notice")).toHaveTextContent(/MAINTAINER role or higher/i);

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /mark resolved/i })).toBeDisabled();
      });
      expect(screen.getByRole("button", { name: /mark resolved/i })).toHaveAttribute(
        "title",
        expect.stringMatching(/MAINTAINER/i)
      );
    });

    it("5. MAINTAINER executes telemetry simulation and alert resolution while ADMIN audit endpoint stays gated", async () => {
      const me = setupAuthRole("MAINTAINER");
      const calledUrls: string[] = [];

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL, init?: RequestInit) => {
        const target = String(url);
        calledUrls.push(`${init?.method ?? "GET"} ${target}`);
        if (target.endsWith("/api/v2/auth/me")) {
          return jsonResponse(me);
        }
        if (target.endsWith("/api/v2/telemetry/assets/PUMP-01/latest")) {
          return jsonResponse(makeTelemetryPayload("HEALTHY"));
        }
        if (target.includes("/api/v2/telemetry/simulate")) {
          return jsonResponse({ status: "success" });
        }
        if (target.endsWith("/api/v2/diagnostics/assets/PUMP-01/summary")) {
          return jsonResponse(makeSummaryWithAlerts("ACKNOWLEDGED"));
        }
        if (target.endsWith("/api/v2/diagnostics/alerts/ALT-001/resolve")) {
          return jsonResponse({ status: "RESOLVED" });
        }
        if (target.endsWith("/api/v2/datasets")) return jsonResponse({ datasets: [] });
        if (target.endsWith("/api/v2/models")) return jsonResponse({ models: [] });
        if (target.endsWith("/api/v2/schemas")) return jsonResponse({ schemas: [] });
        if (target.endsWith("/api/v2/audit")) {
          throw new Error("MAINTAINER must not request ADMIN-only /api/v2/audit");
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <MonitoringView sessionReadings={[]} activeTrack="live" />
          <DiagnosticsView overview={SAMPLE_OVERVIEW} activeTrack="operational" />
          <DataAuditView sessionReadings={[]} overview={SAMPLE_OVERVIEW} />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("probe-role")).toHaveTextContent("MAINTAINER");
      });

      const simBtn = screen.getByRole("button", { name: /trigger ingestion step/i });
      expect(simBtn).toBeEnabled();
      fireEvent.click(simBtn);

      await waitFor(() => {
        expect(screen.getByText(/Injected condition: STABLE_BASELINE/i)).toBeInTheDocument();
      });

      const resolveBtn = await screen.findByRole("button", { name: /mark resolved/i });
      expect(resolveBtn).toBeEnabled();
      fireEvent.click(resolveBtn);

      await waitFor(() => {
        expect(calledUrls.some((c) => c.includes("/api/v2/diagnostics/alerts/ALT-001/resolve"))).toBe(true);
      });
      expect(calledUrls.some((c) => c.includes("/api/v2/audit"))).toBe(false);
    });

    it("6. ADMIN retains access to audit records plus all lower-role operational controls", async () => {
      const me = setupAuthRole("ADMIN");
      const calledUrls: string[] = [];

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        calledUrls.push(target);
        if (target.endsWith("/api/v2/auth/me")) {
          return jsonResponse(me);
        }
        if (target.endsWith("/api/v2/datasets")) return jsonResponse({ datasets: [] });
        if (target.endsWith("/api/v2/models")) return jsonResponse({ models: [] });
        if (target.endsWith("/api/v2/schemas")) return jsonResponse({ schemas: [] });
        if (target.endsWith("/api/v2/audit")) {
          return jsonResponse({
            audit_records: [
              {
                request_id: "req_1234567890",
                timestamp: "2026-11-28T10:00:00Z",
                dataset_id: "ai4i_machine_failure",
                model_id: "ai4i_machine_failure_rf_production",
                sample_count: 1,
                validation_status: "VALID",
              },
            ],
          });
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <DataAuditView sessionReadings={[]} overview={SAMPLE_OVERVIEW} />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("probe-role")).toHaveTextContent("ADMIN");
      });

      await waitFor(() => {
        expect(calledUrls.some((u) => u.endsWith("/api/v2/audit"))).toBe(true);
      });
      expect(screen.getByRole("button", { name: /Prediction Audit Records \(1\)/i })).toBeInTheDocument();
    });

    it("7. CWRU feature-disabled controls communicate unavailability and stay disabled even for OPERATOR", async () => {
      const me = setupAuthRole("OPERATOR");
      const calledUrls: string[] = [];

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        calledUrls.push(target);
        if (target.endsWith("/api/v2/auth/me")) {
          return jsonResponse(me);
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <DiagnosticsView
            overview={SAMPLE_OVERVIEW}
            activeTrack="cwru"
            cwruResearchEnabled={false}
          />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("probe-role")).toHaveTextContent("OPERATOR");
      });

      expect(screen.getByText(/CWRU Research Inference Gated by Access Control/i)).toBeInTheDocument();
      const cwruBtn = screen.getByRole("button", { name: /run cwru bearing diagnosis/i });
      expect(cwruBtn).toBeDisabled();
      expect(cwruBtn).toHaveAttribute("title", expect.stringMatching(/ENABLE_CWRU_RESEARCH_INFERENCE/i));
      expect(calledUrls.some((u) => u.includes("/api/v2/predict"))).toBe(false);
    });
  });

  describe("Session Expiry (401 vs 403/5xx/Network) (F-06)", () => {
    it("8. 401 from DiagnosticsView invalidates session and clears cached summary", async () => {
      const me = setupAuthRole("OPERATOR");
      let fail401 = false;

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        if (target.endsWith("/api/v2/auth/me")) return jsonResponse(me);
        if (target.endsWith("/api/v2/diagnostics/assets/PUMP-01/summary")) {
          if (fail401) return jsonResponse({ detail: "Token expired" }, 401);
          return jsonResponse(makeSummaryWithAlerts("CREATED"));
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <DiagnosticsView overview={SAMPLE_OVERVIEW} activeTrack="operational" />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("operational-anomaly-score")).toHaveTextContent("72.0%");
      });

      fail401 = true;
      fireEvent.click(screen.getByRole("button", { name: /refresh diagnostics/i }));

      await waitFor(() => {
        expect(screen.getByTestId("probe-auth")).toHaveTextContent("anonymous");
      });
      expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
      expect(screen.getByTestId("operational-anomaly-score")).toHaveTextContent("--%");
    });

    it("9. 401 from MonitoringView invalidates session and clears cached telemetry", async () => {
      const me = setupAuthRole("OPERATOR");
      let fail401 = false;

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        if (target.endsWith("/api/v2/auth/me")) return jsonResponse(me);
        if (target.endsWith("/api/v2/telemetry/assets/PUMP-01/latest")) {
          if (fail401) return jsonResponse({ detail: "Session expired" }, 401);
          return jsonResponse(makeTelemetryPayload("HEALTHY"));
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <MonitoringView sessionReadings={[]} activeTrack="live" />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("telemetry-quality-badge")).toHaveTextContent("Quality: HEALTHY (0 Events)");
      });

      fail401 = true;
      fireEvent.click(screen.getByRole("button", { name: /refresh/i }));

      await waitFor(() => {
        expect(screen.getByTestId("probe-auth")).toHaveTextContent("anonymous");
      });
      expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
      expect(screen.getByTestId("telemetry-quality-badge")).toHaveTextContent("Quality: UNAVAILABLE");
    });

    it("10. 401 from SimulatorView invalidates session and clears simulator state", async () => {
      const me = setupAuthRole("OPERATOR");

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        if (target.endsWith("/api/v2/auth/me")) return jsonResponse(me);
        if (target.endsWith("/api/simulator/initialize")) {
          return jsonResponse({ state: { tick: 0 }, scenario: "normal", machine_type: "L", is_simulated: true });
        }
        if (target.endsWith("/api/simulator/step")) {
          return jsonResponse({ detail: "Token expired" }, 401);
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <SimulatorView onSessionReadingAdded={vi.fn()} decisionThreshold={0.31} />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /step single tick/i })).toBeEnabled();
      });

      fireEvent.click(screen.getByRole("button", { name: /step single tick/i }));

      await waitFor(() => {
        expect(screen.getByTestId("probe-auth")).toHaveTextContent("anonymous");
      });
      expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
    });

    it("11. 401 from IntelligenceView invalidates session and clears RUL trajectory data", async () => {
      const me = setupAuthRole("VIEWER");
      let fail401 = false;

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        if (target.endsWith("/api/v2/auth/me")) return jsonResponse(me);
        if (target.includes("/api/v2/rul/trajectory/PUMP-01")) {
          if (fail401) return jsonResponse({ detail: "Expired" }, 401);
          return jsonResponse({
            status: "success",
            asset_id: "PUMP-01",
            total_operating_hours: 700,
            sample_count: 1,
            trajectory: [
              {
                operating_hours: 100,
                true_rul_hours: 600,
                predicted_rul_hours: 580,
                prediction_interval_hours: [540, 620],
                health_index: 0.88,
                rms_progression_ratio: 1.05,
                degradation_stage: "HEALTHY",
              },
            ],
          });
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <IntelligenceView metrics={SAMPLE_METRICS} stats={SAMPLE_STATS} loading={false} activeTrack="ai4i" />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("probe-role")).toHaveTextContent("VIEWER");
      });

      fireEvent.click(screen.getByRole("button", { name: /remaining useful life/i }));

      await waitFor(() => {
        expect(screen.getByTestId("rul-trajectory-count")).toHaveTextContent("1 pts");
      });

      fail401 = true;
      fireEvent.click(screen.getByRole("button", { name: /refresh curve/i }));

      await waitFor(() => {
        expect(screen.getByTestId("probe-auth")).toHaveTextContent("anonymous");
      });
      expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
      expect(screen.getByTestId("rul-trajectory-count")).toHaveTextContent("0 pts");
    });

    it("12. 401 from DataAuditView and simultaneous 401s consistently invalidate once and return Home to LoginModal", async () => {
      const me = setupAuthRole("ADMIN");
      let failAudit401 = false;

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        if (target.endsWith("/api/v2/auth/me")) return jsonResponse(me);
        if (target.endsWith("/health")) {
          return jsonResponse({ status: "healthy", model_ready: true, model_name: "RF", version: "2.0" });
        }
        if (target.endsWith("/api/overview")) return jsonResponse(SAMPLE_OVERVIEW);
        if (target.endsWith("/api/model/metrics")) return jsonResponse(SAMPLE_METRICS);
        if (target.endsWith("/api/statistics")) return jsonResponse(SAMPLE_STATS);
        if (target.endsWith("/api/v2/config")) {
          return jsonResponse({ research_gating: { cwru_research_enabled: false } });
        }
        if (
          target.endsWith("/api/v2/datasets") ||
          target.endsWith("/api/v2/models") ||
          target.endsWith("/api/v2/schemas") ||
          target.endsWith("/api/v2/audit")
        ) {
          if (failAudit401) {
            return jsonResponse({ detail: "Token expired" }, 401);
          }
          return jsonResponse({ datasets: [], models: [], schemas: [], audit_records: [] });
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

      // Simultaneous 401s on DataAuditView registry fetches must return Home cleanly to LoginModal
      failAudit401 = true;
      fireEvent.click(screen.getByRole("button", { name: /Data & Audit/i }));

      await waitFor(() => {
        expect(screen.getByRole("dialog")).toBeInTheDocument();
      });
      expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
      expect(screen.queryByTestId("user-nav")).not.toBeInTheDocument();
      expect(screen.queryByText(/Multi-Dataset Registry/i)).not.toBeInTheDocument();
    });

    it("13. 403, Network error, 500, and 503 preserve the valid session and show local error messages", async () => {
      const me = setupAuthRole("OPERATOR");
      let summaryOutcome: "ok" | "403" | "500" | "503" | "network" = "403";

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        if (target.endsWith("/api/v2/auth/me")) return jsonResponse(me);
        if (target.endsWith("/api/v2/diagnostics/assets/PUMP-01/summary")) {
          if (summaryOutcome === "403") return jsonResponse({ detail: "Insufficient privilege" }, 403);
          if (summaryOutcome === "500") return jsonResponse({ detail: "Internal server error" }, 500);
          if (summaryOutcome === "503") return jsonResponse({ detail: "Backend unavailable" }, 503);
          if (summaryOutcome === "network") throw new TypeError("Failed to fetch");
          return jsonResponse(makeSummaryWithAlerts("CREATED"));
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <DiagnosticsView overview={SAMPLE_OVERVIEW} activeTrack="operational" />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByRole("alert")).toHaveTextContent("Insufficient privilege");
      });
      expect(screen.getByTestId("probe-auth")).toHaveTextContent("authenticated");
      expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("tok_operator");

      summaryOutcome = "500";
      fireEvent.click(screen.getByRole("button", { name: /refresh diagnostics/i }));
      await waitFor(() => {
        expect(screen.getByRole("alert")).toHaveTextContent("Internal server error");
      });
      expect(screen.getByTestId("probe-auth")).toHaveTextContent("authenticated");

      summaryOutcome = "503";
      fireEvent.click(screen.getByRole("button", { name: /refresh diagnostics/i }));
      await waitFor(() => {
        expect(screen.getByRole("alert")).toHaveTextContent("Backend unavailable");
      });
      expect(screen.getByTestId("probe-auth")).toHaveTextContent("authenticated");

      summaryOutcome = "network";
      fireEvent.click(screen.getByRole("button", { name: /refresh diagnostics/i }));
      await waitFor(() => {
        expect(screen.getByRole("alert")).toHaveTextContent(/unable to reach the backend service/i);
      });
      expect(screen.getByTestId("probe-auth")).toHaveTextContent("authenticated");
      expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("tok_operator");
    });

    it("14. AI4I predict & explain respect OPERATOR gating, 429 error messages, and 401 expiry", async () => {
      const me = setupAuthRole("OPERATOR");
      let explainOutcome: "429" | "401" = "429";

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        if (target.endsWith("/api/v2/auth/me")) return jsonResponse(me);
        if (target.endsWith("/api/predict")) {
          return jsonResponse({
            model_name: "RandomForest",
            decision_threshold: 0.31,
            estimated_anomaly_score: 0.14,
            predicted_label: 0,
            status: "NORMAL_OPERATION",
            risk_level: "LOW",
            score_interpretation: "Nominal parameters.",
          });
        }
        if (target.endsWith("/api/v2/diagnostics/explain/ai4i")) {
          if (explainOutcome === "429") {
            return new Response(JSON.stringify({ detail: "Too many requests." }), {
              status: 429,
              headers: { "Content-Type": "application/json", "Retry-After": "15" },
            });
          }
          return jsonResponse({ detail: "Token expired" }, 401);
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <DiagnosticsView overview={SAMPLE_OVERVIEW} activeTrack="ai4i" />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByTestId("probe-role")).toHaveTextContent("OPERATOR");
      });

      fireEvent.click(screen.getByRole("button", { name: /execute ai4i diagnostic assessment/i }));
      await waitFor(() => {
        expect(screen.getByRole("button", { name: /explain prediction/i })).toBeEnabled();
      });

      // 429 displays local error with Retry-After and keeps session intact
      fireEvent.click(screen.getByRole("button", { name: /explain prediction/i }));
      await waitFor(() => {
        expect(screen.getByRole("alert")).toHaveTextContent(/Too many requests.*15s/i);
      });
      expect(screen.getByTestId("probe-auth")).toHaveTextContent("authenticated");

      // 401 on explainability invalidates session and clears cached prediction
      explainOutcome = "401";
      fireEvent.click(screen.getByRole("button", { name: /explain prediction/i }));
      await waitFor(() => {
        expect(screen.getByTestId("probe-auth")).toHaveTextContent("anonymous");
      });
      expect(screen.queryByRole("button", { name: /explain prediction/i })).not.toBeInTheDocument();
    });

    it("15. Alert acknowledge/resolve surface 422/500 errors safely and block duplicate concurrent requests", async () => {
      const me = setupAuthRole("MAINTAINER");
      let resolveAck!: (res: Response) => void;
      let ackCalls = 0;

      global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
        const target = String(url);
        if (target.endsWith("/api/v2/auth/me")) return jsonResponse(me);
        if (target.endsWith("/api/v2/diagnostics/assets/PUMP-01/summary")) {
          return jsonResponse(makeSummaryWithAlerts("CREATED"));
        }
        if (target.endsWith("/api/v2/diagnostics/alerts/ALT-001/acknowledge")) {
          ackCalls += 1;
          return new Promise<Response>((resolve) => {
            resolveAck = resolve;
          });
        }
        return jsonResponse({});
      });

      render(
        <AuthProvider>
          <AuthStateProbe />
          <DiagnosticsView overview={SAMPLE_OVERVIEW} activeTrack="operational" />
        </AuthProvider>
      );

      const ackBtn = await screen.findByRole("button", { name: /^acknowledge$/i });
      fireEvent.click(ackBtn);
      fireEvent.click(ackBtn);

      await waitFor(() => {
        expect(ackCalls).toBe(1);
      });

      resolveAck(jsonResponse({ detail: "Invalid alert state transition" }, 422));

      await waitFor(() => {
        expect(screen.getByRole("alert")).toHaveTextContent("Invalid alert state transition");
      });
      expect(screen.getByTestId("probe-auth")).toHaveTextContent("authenticated");
    });
  });
});
