import React from "react";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { AUTH_STORAGE_KEY, AuthProvider } from "@/context/AuthContext";
import { setAuthToken } from "@/lib/api";
import { LoginModal } from "../LoginModal";
import { UserNav } from "../UserNav";
import { MonitoringView } from "../MonitoringView";
import Home from "@/app/page";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const SAMPLE_OVERVIEW = {
  dataset_name: "AI4I 2020",
  doi: "10.24432/C5HS5C",
  license: "CC BY 4.0",
  total_observations: 10000,
  class_distribution: { normal_count: 9661, failure_count: 339, failure_rate_pct: 3.39 },
  quality_variants: { L: { count: 6000, pct: 60 }, M: { count: 3000, pct: 30 }, H: { count: 1000, pct: 10 } },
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

describe("Stage 5B.2.3 Frontend Authentication Integration", () => {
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

  it("1. renders hydration loading gate and blocks protected API calls until verified", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "hydrating_tok");

    let resolveMe!: (res: Response) => void;
    const fetchMock = vi.fn().mockImplementation((url: RequestInfo | URL) => {
      if (String(url).endsWith("/api/v2/auth/me")) {
        return new Promise<Response>((resolve) => {
          resolveMe = resolve;
        });
      }
      throw new Error(`Protected endpoint called before hydration completed: ${String(url)}`);
    });
    global.fetch = fetchMock;

    render(
      <AuthProvider>
        <Home />
      </AuthProvider>
    );

    expect(screen.getByTestId("auth-hydrating")).toBeInTheDocument();
    expect(screen.queryByTestId("user-nav")).not.toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    resolveMe(jsonResponse({ detail: "Invalid token" }, 401));

    await waitFor(() => {
      expect(screen.getByRole("dialog")).toBeInTheDocument();
    });
  });

  it("2. renders unauthenticated login experience and never fetches protected dashboard data", async () => {
    const fetchSpy = vi.fn();
    global.fetch = fetchSpy;

    render(
      <AuthProvider>
        <Home />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByRole("dialog")).toBeInTheDocument();
    });

    expect(screen.getByLabelText(/username/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/^password$/i)).toBeInTheDocument();
    expect(screen.queryByTestId("user-nav")).not.toBeInTheDocument();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("3. LoginModal supports password masking toggle, invalid credentials (401), and network errors", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse({ detail: "Invalid username or password." }, 401))
      .mockRejectedValueOnce(new TypeError("Failed to fetch"));
    global.fetch = fetchMock;

    render(
      <AuthProvider>
        <LoginModal />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /sign in/i })).toBeEnabled();
    });

    const passwordInput = screen.getByLabelText(/^password$/i) as HTMLInputElement;
    expect(passwordInput.type).toBe("password");
    fireEvent.click(screen.getByRole("button", { name: /show password/i }));
    expect(passwordInput.type).toBe("text");
    fireEvent.click(screen.getByRole("button", { name: /hide password/i }));
    expect(passwordInput.type).toBe("password");

    fireEvent.change(screen.getByLabelText(/username/i), { target: { value: "operator" } });
    fireEvent.change(passwordInput, { target: { value: "wrong-pass" } });
    fireEvent.click(screen.getByRole("button", { name: /sign in/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Invalid username or password.");
    });

    // Network error must NOT falsely report invalid credentials
    fireEvent.click(screen.getByRole("button", { name: /sign in/i }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/unable to reach the authentication service/i);
    });
  });

  it("4. LoginModal prevents duplicate submissions while sign-in is in flight", async () => {
    let resolveLogin!: (res: Response) => void;
    const fetchMock = vi.fn().mockImplementation(() => {
      return new Promise<Response>((resolve) => {
        resolveLogin = resolve;
      });
    });
    global.fetch = fetchMock;

    render(
      <AuthProvider>
        <LoginModal />
      </AuthProvider>
    );

    fireEvent.change(screen.getByLabelText(/username/i), { target: { value: "op1" } });
    fireEvent.change(screen.getByLabelText(/^password$/i), { target: { value: "secret-password-123" } });

    const submitBtn = screen.getByRole("button", { name: /sign in/i });
    fireEvent.click(submitBtn);
    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });
    expect(screen.getByRole("button", { name: /signing in/i })).toBeDisabled();

    resolveLogin(
      jsonResponse({
        access_token: "tok_ok",
        token_type: "Bearer",
        expires_in_seconds: 28800,
        user: { user_id: "u1", username: "op1", email: "op1@plant.local", role: "OPERATOR" },
      })
    );
  });

  it("5. recoverable hydration error shows retry UI without logging out and recovers on retry", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "recoverable_tok");

    const fetchMock = vi
      .fn()
      .mockRejectedValueOnce(new TypeError("Network offline"))
      .mockResolvedValueOnce(
        jsonResponse({
          status: "authenticated",
          user_id: "u_op",
          username: "op_user",
          role: "OPERATOR",
        })
      )
      .mockResolvedValueOnce(jsonResponse({ status: "healthy", model_ready: true, model_name: "RF", version: "2.0" }))
      .mockResolvedValueOnce(jsonResponse(SAMPLE_OVERVIEW))
      .mockResolvedValueOnce(jsonResponse({}))
      .mockResolvedValueOnce(jsonResponse({}))
      .mockResolvedValueOnce(jsonResponse({ research_gating: { cwru_research_enabled: false } }));
    global.fetch = fetchMock;

    render(
      <AuthProvider>
        <Home />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("auth-session-error")).toBeInTheDocument();
    });
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("recoverable_tok");

    fireEvent.click(screen.getByRole("button", { name: /retry verification/i }));

    await waitFor(() => {
      expect(screen.getByTestId("user-nav")).toBeInTheDocument();
    });
    expect(screen.getByTestId("user-nav-username")).toHaveTextContent("op_user");
    expect(screen.getByTestId("user-nav-role")).toHaveTextContent("OPERATOR");
  });

  it("6. UserNav displays authenticated identity and returns to LoginModal on logout", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "active_tok");

    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u_adm", username: "admin_1", role: "ADMIN" });
      }
      if (target.endsWith("/api/v2/auth/logout")) {
        return jsonResponse({ status: "success" });
      }
      if (target.endsWith("/health")) {
        return jsonResponse({ status: "healthy", model_ready: true, model_name: "RF", version: "2.0" });
      }
      if (target.endsWith("/api/overview")) {
        return jsonResponse(SAMPLE_OVERVIEW);
      }
      return jsonResponse({ research_gating: { cwru_research_enabled: false } });
    });

    render(
      <AuthProvider>
        <Home />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("user-nav-username")).toHaveTextContent("admin_1");
      expect(screen.getByTestId("user-nav-role")).toHaveTextContent("ADMIN");
    });

    fireEvent.click(screen.getByRole("button", { name: /sign out/i }));

    await waitFor(() => {
      expect(screen.getByRole("dialog")).toBeInTheDocument();
    });
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
  });

  it("7. role-aware presentation disables MAINTAINER telemetry simulation for VIEWER users", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "viewer_tok");

    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({ status: "authenticated", user_id: "u_v", username: "viewer_1", role: "VIEWER" });
      }
      return jsonResponse({});
    });

    render(
      <AuthProvider>
        <UserNav />
        <MonitoringView sessionReadings={[]} activeTrack="live" />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("user-nav-role")).toHaveTextContent("VIEWER");
    });

    const triggerBtn = screen.getByRole("button", { name: /trigger ingestion step/i });
    expect(triggerBtn).toBeDisabled();
    expect(triggerBtn).toHaveAttribute("title", expect.stringMatching(/MAINTAINER/i));
  });
});
