import { describe, it, expect, beforeEach, vi, afterEach } from "vitest";
import {
  setAuthToken,
  getAuthToken,
  apiFetch,
  ApiError,
  AuthenticationRequiredError,
  checkBackendHealth,
  loginUser,
  fetchCurrentUser,
  logoutUser,
  fetchOverviewData,
  fetchModelMetrics,
  fetchStatistics,
  predictTelemetry,
  initializeSimulator,
  stepSimulator,
  fetchV2PlatformConfig,
  fetchV2Datasets,
  fetchV2Models,
  fetchV2Schemas,
  fetchV2AuditTrail,
  predictV2,
  fetchTelemetryAssets,
  fetchAssetTelemetry,
  triggerTelemetrySimulation,
  fetchTelemetryHealth,
  fetchAssetDiagnosticSummary,
  fetchConditionTrends,
  fetchAlerts,
  acknowledgeAlert,
  resolveAlert,
  explainAi4i,
  explainCwru,
  predictRUL,
  fetchRULTrajectory,
  fetchRULBenchmarks,
} from "../api";

describe("Frontend API Client & Token Management", () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    setAuthToken(null);
    vi.restoreAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
    setAuthToken(null);
  });

  // -------------------------------------------------------------
  // 1. Token Handling Tests
  // -------------------------------------------------------------

  it("1. setAuthToken() stores the active token in memory", () => {
    expect(getAuthToken()).toBeNull();
    setAuthToken("sample_jwt_token_123");
    expect(getAuthToken()).toBe("sample_jwt_token_123");
  });

  it("2. Protected requests attach the correct Bearer header", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ status: "ok" }),
    });
    global.fetch = mockFetch;

    setAuthToken("sample_bearer_token");
    await apiFetch("/api/overview");

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [, options] = mockFetch.mock.calls[0];
    const headers = new Headers(options.headers);
    expect(headers.get("Authorization")).toBe("Bearer sample_bearer_token");
  });

  it("3. Updating the token updates subsequent requests", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ status: "ok" }),
    });
    global.fetch = mockFetch;

    setAuthToken("token_v1");
    await apiFetch("/api/overview");
    let [, options] = mockFetch.mock.calls[0];
    expect(new Headers(options.headers).get("Authorization")).toBe("Bearer token_v1");

    setAuthToken("token_v2_updated");
    await apiFetch("/api/overview");
    [, options] = mockFetch.mock.calls[1];
    expect(new Headers(options.headers).get("Authorization")).toBe("Bearer token_v2_updated");
  });

  it("4. Clearing the token removes the Authorization header and causes protected calls to fail locally", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ status: "ok" }),
    });
    global.fetch = mockFetch;

    setAuthToken("valid_token");
    setAuthToken(null);
    expect(getAuthToken()).toBeNull();

    await expect(apiFetch("/api/overview")).rejects.toThrow(AuthenticationRequiredError);
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it("5. Protected calls without a token do not reach fetch", async () => {
    const mockFetch = vi.fn();
    global.fetch = mockFetch;

    setAuthToken(null);

    await expect(fetchOverviewData()).rejects.toThrow(AuthenticationRequiredError);
    await expect(predictTelemetry({
      Type: "L",
      "Air temperature [K]": 300,
      "Process temperature [K]": 310,
      "Rotational speed [rpm]": 1500,
      "Torque [Nm]": 40,
      "Tool wear [min]": 10,
    })).rejects.toThrow(AuthenticationRequiredError);

    expect(mockFetch).not.toHaveBeenCalled();
  });

  // -------------------------------------------------------------
  // 2. Public API Behavior
  // -------------------------------------------------------------

  it("6. Login never receives an Authorization header", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ access_token: "new_tok" }),
    });
    global.fetch = mockFetch;

    // Even if an old token existed in memory
    setAuthToken("stale_token_before_login");
    await loginUser("operator1", "SecurePass12345!");

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [url, options] = mockFetch.mock.calls[0];
    expect(url).toContain("/api/v2/auth/login");
    const headers = new Headers(options.headers);
    expect(headers.get("Authorization")).toBeNull();
  });

  it("7. Health checks never receive an Authorization header", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ status: "healthy" }),
    });
    global.fetch = mockFetch;

    setAuthToken("authenticated_token");
    await checkBackendHealth();

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [url, options] = mockFetch.mock.calls[0];
    expect(url).toContain("/health");
    const headers = new Headers(options.headers);
    expect(headers.get("Authorization")).toBeNull();
  });

  it("8. Public requests remain public even when an authenticated token exists", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ public_info: true }),
    });
    global.fetch = mockFetch;

    setAuthToken("existing_token_xyz");
    await apiFetch("/health", { isPublic: true });

    const [, options] = mockFetch.mock.calls[0];
    const headers = new Headers(options.headers);
    expect(headers.get("Authorization")).toBeNull();
  });

  // -------------------------------------------------------------
  // 3. Authentication Methods
  // -------------------------------------------------------------

  it("9. /api/v2/auth/me sends the correct bearer token", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ username: "admin", role: "ADMIN" }),
    });
    global.fetch = mockFetch;

    // Explicit token
    await fetchCurrentUser("explicit_me_token");
    let [, options] = mockFetch.mock.calls[0];
    expect(new Headers(options.headers).get("Authorization")).toBe("Bearer explicit_me_token");

    // In-memory token fallback
    setAuthToken("memory_me_token");
    await fetchCurrentUser();
    [, options] = mockFetch.mock.calls[1];
    expect(new Headers(options.headers).get("Authorization")).toBe("Bearer memory_me_token");
  });

  it("10. /api/v2/auth/logout sends the correct bearer token", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ status: "success" }),
    });
    global.fetch = mockFetch;

    setAuthToken("logout_memory_token");
    await logoutUser();
    let [, options] = mockFetch.mock.calls[0];
    expect(new Headers(options.headers).get("Authorization")).toBe("Bearer logout_memory_token");

    await logoutUser("logout_explicit_token");
    [, options] = mockFetch.mock.calls[1];
    expect(new Headers(options.headers).get("Authorization")).toBe("Bearer logout_explicit_token");
  });

  it("11. Failed login returns a typed 401 without clearing an existing token automatically", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 401,
      headers: new Headers(),
      text: async () => JSON.stringify({ detail: "Invalid username or password." }),
    });
    global.fetch = mockFetch;

    setAuthToken("prior_active_token");

    await expect(loginUser("wrong_user", "bad_pass")).rejects.toMatchObject({
      name: "ApiError",
      status: 401,
      detail: "Invalid username or password.",
    });

    // Login failure does not inadvertently mutate the memory token
    expect(getAuthToken()).toBe("prior_active_token");
  });

  // -------------------------------------------------------------
  // 4. HTTP Error Behavior
  // -------------------------------------------------------------

  it("12. Protected 401 responses expose their status and server detail", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 401,
      headers: new Headers({ "WWW-Authenticate": "Bearer" }),
      text: async () => JSON.stringify({ detail: "Invalid or expired access token. Please re-authenticate." }),
    });
    global.fetch = mockFetch;

    setAuthToken("expired_token");

    try {
      await fetchOverviewData();
      expect.fail("Should have thrown ApiError");
    } catch (err: any) {
      expect(err).toBeInstanceOf(ApiError);
      expect(err.status).toBe(401);
      expect(err.detail).toBe("Invalid or expired access token. Please re-authenticate.");
    }
  });

  it("13. Protected 403 responses remain distinguishable from 401", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 403,
      headers: new Headers(),
      text: async () => JSON.stringify({ detail: "Access denied. Required role: 'MAINTAINER', your role: 'VIEWER'." }),
    });
    global.fetch = mockFetch;

    setAuthToken("viewer_token");

    try {
      await triggerTelemetrySimulation("fault");
      expect.fail("Should have thrown ApiError");
    } catch (err: any) {
      expect(err).toBeInstanceOf(ApiError);
      expect(err.status).toBe(403);
      expect(err.status).not.toBe(401);
      expect(err.detail).toContain("Required role: 'MAINTAINER'");
    }
  });

  it("14. 429 responses preserve rate-limit information", async () => {
    // 14a. Via Retry-After header
    const mockFetchHeader = vi.fn().mockResolvedValue({
      ok: false,
      status: 429,
      headers: new Headers({ "Retry-After": "45" }),
      text: async () => JSON.stringify({ detail: "Rate limit exceeded" }),
    });
    global.fetch = mockFetchHeader;

    try {
      await loginUser("user", "pass");
      expect.fail("Should have thrown ApiError");
    } catch (err: any) {
      expect(err).toBeInstanceOf(ApiError);
      expect(err.status).toBe(429);
      expect(err.retryAfter).toBe(45);
    }

    // 14b. Via detail string parsing
    const mockFetchDetail = vi.fn().mockResolvedValue({
      ok: false,
      status: 429,
      headers: new Headers(),
      text: async () => JSON.stringify({ detail: "Rate limit exceeded. Retry in 60s." }),
    });
    global.fetch = mockFetchDetail;

    try {
      await loginUser("user", "pass");
      expect.fail("Should have thrown ApiError");
    } catch (err: any) {
      expect(err).toBeInstanceOf(ApiError);
      expect(err.status).toBe(429);
      expect(err.retryAfter).toBe(60);
    }
  });

  it("15. Network errors are handled without corrupting authentication state", async () => {
    const mockFetch = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    global.fetch = mockFetch;

    setAuthToken("resilient_token");

    try {
      await fetchOverviewData();
      expect.fail("Should have thrown ApiError");
    } catch (err: any) {
      expect(err).toBeInstanceOf(ApiError);
      expect(err.status).toBe(0);
      expect(err.isNetworkError).toBe(true);
      expect(err.message).toContain("Network error");
    }

    // Token remains intact
    expect(getAuthToken()).toBe("resilient_token");
  });

  it("16. Malformed or non-JSON error responses are handled safely", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 502,
      headers: new Headers(),
      text: async () => "<html><body>502 Bad Gateway</body></html>",
    });
    global.fetch = mockFetch;

    setAuthToken("valid_token");

    try {
      await fetchOverviewData();
      expect.fail("Should have thrown ApiError");
    } catch (err: any) {
      expect(err).toBeInstanceOf(ApiError);
      expect(err.status).toBe(502);
      expect(err.detail).toContain("502 Bad Gateway");
    }
  });

  // -------------------------------------------------------------
  // 5. Endpoint Correctness
  // -------------------------------------------------------------

  it("17. Asset telemetry uses the actual /latest route and canonical quality contract", async () => {
    const backendTelemetryPayload = {
      asset_id: "PUMP-01",
      asset_name: "Centrifugal Slurry Pump #1",
      operating_status: "OPERATIONAL",
      latest_feature: null,
      latest_window: null,
      sensor_readings: {},
      data_quality: {
        status: "HEALTHY",
        received_batches: 3,
        accepted_batches: 3,
        rejected_batches: 0,
        duplicate_batches: 0,
        sequence_gaps: 0,
        out_of_order_batches: 0,
        total_samples_ingested: 6144,
        active_sensor_channels: 1,
        total_quality_events: 0,
        recent_quality_events: [],
      },
    };
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => backendTelemetryPayload,
    });
    global.fetch = mockFetch;

    setAuthToken("operator_token");
    const telemetry = await fetchAssetTelemetry("PUMP-01");

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [url] = mockFetch.mock.calls[0];
    expect(url).toContain("/api/v2/telemetry/assets/PUMP-01/latest");
    expect(url).not.toContain("/telemetry/assets/PUMP-01/telemetry");
    expect(telemetry.data_quality?.status).toBe("HEALTHY");
    expect(telemetry.data_quality?.total_quality_events).toBe(0);
  });

  it("18. Existing API wrappers continue to use their correct methods, payloads, and routes", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ status: "success" }),
    });
    global.fetch = mockFetch;

    setAuthToken("admin_token");

    // Overview
    await fetchOverviewData();
    expect(mockFetch).toHaveBeenLastCalledWith(expect.stringContaining("/api/overview"), expect.anything());

    // Predict v1
    await predictTelemetry({
      Type: "L",
      "Air temperature [K]": 300,
      "Process temperature [K]": 310,
      "Rotational speed [rpm]": 1500,
      "Torque [Nm]": 40,
      "Tool wear [min]": 10,
    });
    expect(mockFetch).toHaveBeenLastCalledWith(
      expect.stringContaining("/api/predict"),
      expect.objectContaining({ method: "POST" })
    );

    // Simulator step
    await stepSimulator({ tick: 1 });
    expect(mockFetch).toHaveBeenLastCalledWith(
      expect.stringContaining("/api/simulator/step"),
      expect.objectContaining({ method: "POST" })
    );

    // V2 Predict
    await predictV2({
      dataset_id: "ai4i",
      task_id: "classification",
      records: {},
    });
    expect(mockFetch).toHaveBeenLastCalledWith(
      expect.stringContaining("/api/v2/predict"),
      expect.objectContaining({ method: "POST" })
    );

    // Diagnostics summary (canonical backend DiagnosticSummary contract)
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        asset_id: "ASSET-01",
        timestamp: "2026-11-28T10:00:00Z",
        operating_status: "OPERATIONAL",
        data_quality_status: "HEALTHY",
        current_anomaly_level: "LOW",
        current_anomaly_score: 0.42,
        active_alerts_count: 0,
        active_alerts: [],
        feature_deviations: [
          {
            feature_name: "rms_g",
            current_value: 0.12,
            baseline_median: 0.08,
            z_score: 2.7,
            direction: "HIGH",
          },
        ],
      }),
    });
    const diagSummary = await fetchAssetDiagnosticSummary("ASSET-01");
    expect(mockFetch).toHaveBeenLastCalledWith(
      expect.stringContaining("/api/v2/diagnostics/assets/ASSET-01/summary"),
      expect.anything()
    );
    expect(diagSummary.current_anomaly_score).toBe(0.42);
    expect(diagSummary.feature_deviations).toHaveLength(1);

    // Acknowledge alert
    await acknowledgeAlert("ALT-01", "Operator1");
    expect(mockFetch).toHaveBeenLastCalledWith(
      expect.stringContaining("/api/v2/diagnostics/alerts/ALT-01/acknowledge"),
      expect.objectContaining({ method: "POST" })
    );

    // Resolve alert
    await resolveAlert("ALT-01", "Maintainer1", "Fixed");
    expect(mockFetch).toHaveBeenLastCalledWith(
      expect.stringContaining("/api/v2/diagnostics/alerts/ALT-01/resolve"),
      expect.objectContaining({ method: "POST" })
    );

    // Explain CWRU
    await explainCwru({ de_rms: 0.15 } as any, "cwru_bearing_fault_4class_rf_v1");
    expect(mockFetch).toHaveBeenLastCalledWith(
      expect.stringContaining("/api/v2/diagnostics/explain/cwru?model_id=cwru_bearing_fault_4class_rf_v1"),
      expect.objectContaining({ method: "POST" })
    );

    // RUL predict
    await predictRUL("ASSET-01");
    expect(mockFetch).toHaveBeenLastCalledWith(
      expect.stringContaining("/api/v2/rul/predict"),
      expect.objectContaining({ method: "POST" })
    );

    // Audit trail
    await fetchV2AuditTrail();
    expect(mockFetch).toHaveBeenLastCalledWith(expect.stringContaining("/api/v2/audit"), expect.anything());
  });
});
