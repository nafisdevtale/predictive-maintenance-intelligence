import React from "react";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { AUTH_STORAGE_KEY, AuthProvider } from "@/context/AuthContext";
import { setAuthToken } from "@/lib/api";
import { DiagnosticsView } from "../DiagnosticsView";
import { MonitoringView } from "../MonitoringView";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Stage 5B.3.2 Contracts & Operational Views", () => {
  const originalFetch = global.fetch;
  const originalResizeObserver = global.ResizeObserver;

  beforeEach(() => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "test_op_token");
    setAuthToken("test_op_token");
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

  it("1. DiagnosticsView renders canonical current_anomaly_score and feature_deviations without NaN", async () => {
    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u1", username: "op", role: "OPERATOR" });
      }
      if (target.endsWith("/api/v2/diagnostics/assets/PUMP-01/summary")) {
        return jsonResponse({
          asset_id: "PUMP-01",
          timestamp: "2026-11-28T10:00:00Z",
          operating_status: "OPERATIONAL",
          data_quality_status: "HEALTHY",
          current_anomaly_level: "HIGH",
          current_anomaly_score: 0.785,
          active_alerts_count: 1,
          active_alerts: [],
          latest_features: null,
          feature_deviations: [
            {
              feature_name: "rms_g",
              current_value: 0.65,
              baseline_median: 0.078,
              z_score: 3.8,
              direction: "HIGH",
            },
          ],
        });
      }
      return jsonResponse({});
    });

    render(
      <AuthProvider>
        <DiagnosticsView overview={null} activeTrack="operational" />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("operational-anomaly-score")).toHaveTextContent("78.5%");
    });
    expect(screen.getByTestId("operational-anomaly-level")).toHaveTextContent("HIGH");
    expect(screen.getByText("rms_g")).toBeInTheDocument();
    expect(screen.getByText("3.8σ")).toBeInTheDocument();
    expect(screen.getByTestId("operational-condition-narrative")).toHaveTextContent(
      /Anomaly level: HIGH.*rms_g \(3.8σ HIGH\)/
    );
  });

  it("2. DiagnosticsView safely guards missing or non-finite anomaly values", async () => {
    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u1", username: "op", role: "OPERATOR" });
      }
      if (target.endsWith("/api/v2/diagnostics/assets/PUMP-01/summary")) {
        return jsonResponse({
          asset_id: "PUMP-01",
          timestamp: "2026-11-28T10:00:00Z",
          operating_status: "OPERATIONAL",
          data_quality_status: "UNKNOWN",
          current_anomaly_level: "LOW",
          current_anomaly_score: null,
          active_alerts_count: 0,
          active_alerts: [],
          feature_deviations: [
            {
              feature_name: "crest_factor",
              current_value: null,
              baseline_median: 3.35,
              z_score: null,
              direction: "LOW",
            },
          ],
        });
      }
      return jsonResponse({});
    });

    render(
      <AuthProvider>
        <DiagnosticsView overview={null} activeTrack="operational" />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("operational-anomaly-level")).toHaveTextContent("LOW");
    });
    expect(screen.getByTestId("operational-anomaly-score")).toHaveTextContent("--%");
    expect(screen.getByTestId("operational-anomaly-score").textContent).not.toContain("NaN");
    expect(screen.getByText("crest_factor")).toBeInTheDocument();
  });

  it("3. MonitoringView displays HEALTHY when total_quality_events is zero", async () => {
    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u1", username: "op", role: "OPERATOR" });
      }
      if (target.endsWith("/api/v2/telemetry/assets/PUMP-01/latest")) {
        return jsonResponse({
          asset_id: "PUMP-01",
          asset_name: "Centrifugal Slurry Pump #1",
          operating_status: "OPERATIONAL",
          latest_feature: null,
          latest_window: null,
          sensor_readings: {},
          data_quality: {
            status: "HEALTHY",
            received_batches: 5,
            accepted_batches: 5,
            rejected_batches: 0,
            duplicate_batches: 0,
            sequence_gaps: 0,
            out_of_order_batches: 0,
            total_samples_ingested: 10240,
            active_sensor_channels: 1,
            total_quality_events: 0,
            recent_quality_events: [],
          },
        });
      }
      return jsonResponse({});
    });

    render(
      <AuthProvider>
        <MonitoringView sessionReadings={[]} activeTrack="live" />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("telemetry-quality-badge")).toHaveTextContent("Quality: HEALTHY (0 Events)");
    });
    expect(screen.getByTestId("telemetry-quality-counters")).toHaveTextContent("Received5");
  });

  it("4. MonitoringView shows WARNING and DEGRADED states accurately when quality anomalies exist", async () => {
    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u1", username: "op", role: "OPERATOR" });
      }
      if (target.endsWith("/api/v2/telemetry/assets/PUMP-01/latest")) {
        return jsonResponse({
          asset_id: "PUMP-01",
          asset_name: "Centrifugal Slurry Pump #1",
          operating_status: "OPERATIONAL",
          latest_feature: null,
          latest_window: null,
          sensor_readings: {},
          data_quality: {
            status: "DEGRADED",
            received_batches: 10,
            accepted_batches: 7,
            rejected_batches: 2,
            duplicate_batches: 1,
            sequence_gaps: 3,
            out_of_order_batches: 0,
            total_samples_ingested: 14336,
            active_sensor_channels: 1,
            total_quality_events: 4,
            recent_quality_events: [],
          },
        });
      }
      return jsonResponse({});
    });

    render(
      <AuthProvider>
        <MonitoringView sessionReadings={[]} activeTrack="live" />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("telemetry-quality-badge")).toHaveTextContent("Quality: DEGRADED (4 Events)");
    });
    expect(screen.getByTestId("telemetry-quality-counters")).toHaveTextContent("Rejected2");
    expect(screen.getByTestId("telemetry-quality-counters")).toHaveTextContent("Duplicates1");
    expect(screen.getByTestId("telemetry-quality-counters")).toHaveTextContent("Seq Gaps3");
  });

  it("5. MonitoringView shows UNAVAILABLE instead of HEALTHY when telemetry quality fetch fails", async () => {
    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u1", username: "op", role: "OPERATOR" });
      }
      if (target.endsWith("/api/v2/telemetry/assets/PUMP-01/latest")) {
        return jsonResponse({ detail: "Backend unavailable" }, 503);
      }
      return jsonResponse({});
    });

    render(
      <AuthProvider>
        <MonitoringView sessionReadings={[]} activeTrack="live" />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Backend unavailable");
    });
    expect(screen.getByTestId("telemetry-quality-badge")).toHaveTextContent("Quality: UNAVAILABLE");
    expect(screen.getByTestId("telemetry-quality-badge")).not.toHaveTextContent("HEALTHY");
  });
});
