import React, { StrictMode } from "react";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { act, render, screen, waitFor } from "@testing-library/react";
import {
  AUTH_STORAGE_KEY,
  AuthProvider,
  useAuth,
  type AuthContextValue,
} from "../AuthContext";
import { ApiError, getAuthToken, setAuthToken } from "@/lib/api";

function TestConsumer({
  onAuth,
}: {
  onAuth?: (ctx: AuthContextValue) => void;
}) {
  const auth = useAuth();
  React.useEffect(() => {
    onAuth?.(auth);
  });

  return (
    <div>
      <span data-testid="hydrating">{String(auth.isHydrating)}</span>
      <span data-testid="authenticated">{String(auth.isAuthenticated)}</span>
      <span data-testid="username">{auth.user?.username ?? "none"}</span>
      <span data-testid="role">{auth.user?.role ?? "none"}</span>
      <span data-testid="session-error">{auth.sessionError ?? "none"}</span>
    </div>
  );
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("AuthContext & Session Hydration", () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    window.sessionStorage.clear();
    setAuthToken(null);
    vi.restoreAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
    window.sessionStorage.clear();
    setAuthToken(null);
  });

  it("1. settles to unauthenticated when no stored token exists", async () => {
    const fetchSpy = vi.fn();
    global.fetch = fetchSpy;

    render(
      <AuthProvider>
        <TestConsumer />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("hydrating")).toHaveTextContent("false");
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(screen.getByTestId("username")).toHaveTextContent("none");
    expect(screen.getByTestId("session-error")).toHaveTextContent("none");
    expect(getAuthToken()).toBeNull();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("2. hydrates authenticated user from sessionStorage via GET /api/v2/auth/me", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "valid_token_abc");

    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({
        status: "authenticated",
        user_id: "usr_01",
        username: "operator_one",
        role: "OPERATOR",
        expires_at: 1999999999,
      })
    );
    global.fetch = fetchMock;

    render(
      <AuthProvider>
        <TestConsumer />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("hydrating")).toHaveTextContent("false");
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/api\/v2\/auth\/me$/);
    const headers = new Headers(init?.headers);
    expect(headers.get("Authorization")).toBe("Bearer valid_token_abc");

    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("operator_one");
    expect(screen.getByTestId("role")).toHaveTextContent("OPERATOR");
    expect(getAuthToken()).toBe("valid_token_abc");
  });

  it("3. invalid or expired stored token (401) triggers one invalidation and clears storage", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "expired_token_xyz");
    const removeSpy = vi.spyOn(Storage.prototype, "removeItem");

    global.fetch = vi.fn().mockResolvedValue(
      jsonResponse({ detail: "Invalid or expired access token." }, 401)
    );

    render(
      <AuthProvider>
        <TestConsumer />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("hydrating")).toHaveTextContent("false");
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(screen.getByTestId("username")).toHaveTextContent("none");
    expect(screen.getByTestId("session-error")).toHaveTextContent("none");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
    expect(getAuthToken()).toBeNull();
    expect(removeSpy).toHaveBeenCalledTimes(1);
  });

  it("4. network or 5xx error during hydration preserves token and surfaces recoverable error", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "persisted_token_503");

    global.fetch = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));

    render(
      <AuthProvider>
        <TestConsumer />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("hydrating")).toHaveTextContent("false");
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(screen.getByTestId("session-error")).not.toHaveTextContent("none");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("persisted_token_503");
    expect(getAuthToken()).toBe("persisted_token_503");
  });

  it("5. retryHydration recovers session after transient network failure", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "retry_token_123");

    const fetchMock = vi
      .fn()
      .mockRejectedValueOnce(new TypeError("Network offline"))
      .mockResolvedValueOnce(
        jsonResponse({
          status: "authenticated",
          user_id: "usr_admin",
          username: "admin_user",
          role: "ADMIN",
          expires_at: 1999999999,
        })
      );
    global.fetch = fetchMock;

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("hydrating")).toHaveTextContent("false");
    });
    expect(screen.getByTestId("session-error")).not.toHaveTextContent("none");

    await act(async () => {
      await latestCtx.retryHydration();
    });

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("admin_user");
    expect(screen.getByTestId("session-error")).toHaveTextContent("none");
  });

  it("6. login stores token in sessionStorage, sets API token, and establishes user", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({
        access_token: "fresh_login_token",
        token_type: "Bearer",
        expires_in_seconds: 28800,
        user: {
          user_id: "usr_maint",
          username: "maintainer_1",
          email: "maint@plant.local",
          role: "MAINTAINER",
        },
      })
    );
    global.fetch = fetchMock;

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("hydrating")).toHaveTextContent("false");
    });

    await act(async () => {
      const loggedIn = await latestCtx.login("maintainer_1", "correct-horse-battery");
      expect(loggedIn.username).toBe("maintainer_1");
      expect(loggedIn.role).toBe("MAINTAINER");
    });

    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("fresh_login_token");
    expect(getAuthToken()).toBe("fresh_login_token");
    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("maintainer_1");
  });

  it("7. failed login surfaces error to caller without invalidating an existing session", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "existing_valid_token");

    const fetchMock = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({
          status: "authenticated",
          user_id: "usr_op",
          username: "active_op",
          role: "OPERATOR",
        });
      }
      if (target.endsWith("/api/v2/auth/login")) {
        return jsonResponse({ detail: "Invalid username or password." }, 401);
      }
      throw new Error(`Unexpected URL: ${target}`);
    });
    global.fetch = fetchMock;

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    });

    let caughtError: unknown;
    await act(async () => {
      try {
        await latestCtx.login("other_user", "wrong_password");
      } catch (err) {
        caughtError = err;
      }
    });

    expect(caughtError).toBeInstanceOf(ApiError);
    expect((caughtError as ApiError).status).toBe(401);
    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("active_op");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("existing_valid_token");
    expect(getAuthToken()).toBe("existing_valid_token");
  });

  it("8. logout calls backend /api/v2/auth/logout with bearer token before clearing local state", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "logout_token_999");

    let tokenDuringLogoutFetch: string | null = null;
    const fetchMock = vi.fn().mockImplementation(async (url: RequestInfo | URL, init?: RequestInit) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({
          status: "authenticated",
          user_id: "usr_1",
          username: "viewer_1",
          role: "VIEWER",
        });
      }
      if (target.endsWith("/api/v2/auth/logout")) {
        const headers = new Headers(init?.headers);
        tokenDuringLogoutFetch = headers.get("Authorization");
        expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("logout_token_999");
        return jsonResponse({ status: "success", message: "Logged out" });
      }
      throw new Error(`Unexpected URL: ${target}`);
    });
    global.fetch = fetchMock;

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    });

    await act(async () => {
      await latestCtx.logout();
    });

    expect(tokenDuringLogoutFetch).toBe("Bearer logout_token_999");
    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(screen.getByTestId("username")).toHaveTextContent("none");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
    expect(getAuthToken()).toBeNull();
  });

  it("9. logout still clears local token and user state when backend fails", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "offline_logout_token");

    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      if (String(url).endsWith("/api/v2/auth/me")) {
        return jsonResponse({
          status: "authenticated",
          user_id: "usr_1",
          username: "op_offline",
          role: "OPERATOR",
        });
      }
      throw new TypeError("Backend unreachable");
    });

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    });

    await act(async () => {
      await latestCtx.logout();
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
    expect(getAuthToken()).toBeNull();
  });

  it("10. prevents duplicate concurrent logout requests", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "dup_logout_token");

    let logoutCalls = 0;
    let resolveLogout!: () => void;
    const logoutGate = new Promise<void>((resolve) => {
      resolveLogout = resolve;
    });

    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      if (String(url).endsWith("/api/v2/auth/me")) {
        return jsonResponse({
          status: "authenticated",
          user_id: "usr_1",
          username: "admin_dup",
          role: "ADMIN",
        });
      }
      if (String(url).endsWith("/api/v2/auth/logout")) {
        logoutCalls += 1;
        await logoutGate;
        return jsonResponse({ status: "success" });
      }
      throw new Error("Unexpected URL");
    });

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    });

    await act(async () => {
      const p1 = latestCtx.logout();
      const p2 = latestCtx.logout();
      resolveLogout();
      await Promise.all([p1, p2]);
    });

    expect(logoutCalls).toBe(1);
    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
  });

  it("11. 401 session invalidation is idempotent across concurrent calls", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "concurrent_401_token");
    const removeSpy = vi.spyOn(Storage.prototype, "removeItem");

    global.fetch = vi.fn().mockResolvedValue(
      jsonResponse({
        status: "authenticated",
        user_id: "usr_1",
        username: "op_401",
        role: "OPERATOR",
      })
    );

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    });

    act(() => {
      latestCtx.handleApiError(new ApiError(401, "Expired token"));
      latestCtx.handleApiError(new ApiError(401, "Expired token"));
      latestCtx.invalidateSession();
    });

    expect(removeSpy).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(getAuthToken()).toBeNull();
  });

  it("12. HTTP 403 Forbidden never invalidates the authenticated session", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "viewer_token_403");

    global.fetch = vi.fn().mockResolvedValue(
      jsonResponse({
        status: "authenticated",
        user_id: "usr_v",
        username: "viewer_user",
        role: "VIEWER",
      })
    );

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    });

    act(() => {
      latestCtx.handleApiError(new ApiError(403, "Access denied. Required role: 'ADMIN'."));
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("viewer_user");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("viewer_token_403");
    expect(getAuthToken()).toBe("viewer_token_403");
  });

  it("13. handles React StrictMode double-mount and unmount cleanup safely", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "strict_mode_token");

    let resolveSecondMe!: (res: Response) => void;
    let callCount = 0;
    global.fetch = vi.fn().mockImplementation(() => {
      callCount += 1;
      if (callCount === 1) {
        return new Promise<Response>(() => {
          // Intentionally never resolves to simulate superseded mount pass
        });
      }
      return new Promise<Response>((resolve) => {
        resolveSecondMe = resolve;
      });
    });

    const { unmount } = render(
      <StrictMode>
        <AuthProvider>
          <TestConsumer />
        </AuthProvider>
      </StrictMode>
    );

    await waitFor(() => {
      expect(callCount).toBe(2);
    });

    await act(async () => {
      resolveSecondMe(
        jsonResponse({
          status: "authenticated",
          user_id: "usr_strict",
          username: "strict_admin",
          role: "ADMIN",
        })
      );
    });

    await waitFor(() => {
      expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
      expect(screen.getByTestId("username")).toHaveTextContent("strict_admin");
    });

    // Unmount cleanup should not throw or mutate state afterwards
    unmount();
  });

  it("14. enforces role hierarchy helper and rejects useAuth outside AuthProvider", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "maint_token");

    global.fetch = vi.fn().mockResolvedValue(
      jsonResponse({
        status: "authenticated",
        user_id: "usr_m",
        username: "maint_user",
        role: "MAINTAINER",
      })
    );

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    });

    expect(latestCtx.hasRole("VIEWER")).toBe(true);
    expect(latestCtx.hasRole("OPERATOR")).toBe(true);
    expect(latestCtx.hasRole("MAINTAINER")).toBe(true);
    expect(latestCtx.hasRole("ADMIN")).toBe(false);

    const Outside = () => {
      useAuth();
      return null;
    };
    const consoleSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    expect(() => render(<Outside />)).toThrow("useAuth must be used within an AuthProvider.");
    consoleSpy.mockRestore();
  });

  it("15. login B completing while logout A is pending is not cleared when logout A finishes", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "token_A");

    let resolveLogoutA!: (res: Response) => void;
    global.fetch = vi.fn().mockImplementation((url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return Promise.resolve(
          jsonResponse({
            status: "authenticated",
            user_id: "usr_A",
            username: "user_A",
            role: "OPERATOR",
          })
        );
      }
      if (target.endsWith("/api/v2/auth/logout")) {
        return new Promise<Response>((resolve) => {
          resolveLogoutA = resolve;
        });
      }
      if (target.endsWith("/api/v2/auth/login")) {
        return Promise.resolve(
          jsonResponse({
            access_token: "token_B",
            token_type: "Bearer",
            expires_in_seconds: 28800,
            user: {
              user_id: "usr_B",
              username: "user_B",
              email: "b@plant.local",
              role: "ADMIN",
            },
          })
        );
      }
      throw new Error(`Unexpected URL: ${target}`);
    });

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("username")).toHaveTextContent("user_A");
    });

    let logoutPromise!: Promise<void>;
    act(() => {
      logoutPromise = latestCtx.logout();
    });

    await act(async () => {
      await latestCtx.login("user_B", "valid-password-B");
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("user_B");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("token_B");
    expect(getAuthToken()).toBe("token_B");

    await act(async () => {
      resolveLogoutA(jsonResponse({ status: "success" }));
      await logoutPromise;
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("user_B");
    expect(screen.getByTestId("role")).toHaveTextContent("ADMIN");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("token_B");
    expect(getAuthToken()).toBe("token_B");
  });

  it("16. logout starting while /auth/me is pending prevents late /auth/me from restoring auth", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "pending_me_token");

    let resolveMe!: (res: Response) => void;
    global.fetch = vi.fn().mockImplementation((url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return new Promise<Response>((resolve) => {
          resolveMe = resolve;
        });
      }
      if (target.endsWith("/api/v2/auth/logout")) {
        return Promise.resolve(jsonResponse({ status: "success" }));
      }
      throw new Error(`Unexpected URL: ${target}`);
    });

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(resolveMe).toBeDefined();
    });

    await act(async () => {
      await latestCtx.logout();
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(screen.getByTestId("hydrating")).toHaveTextContent("false");

    await act(async () => {
      resolveMe(
        jsonResponse({
          status: "authenticated",
          user_id: "usr_late",
          username: "late_user",
          role: "ADMIN",
        })
      );
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(screen.getByTestId("username")).toHaveTextContent("none");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBeNull();
    expect(getAuthToken()).toBeNull();
  });

  it("17. late /auth/me 200 response arriving after newer login does not overwrite new user", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "stale_token_1");

    let resolveStaleMe!: (res: Response) => void;
    global.fetch = vi.fn().mockImplementation((url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return new Promise<Response>((resolve) => {
          resolveStaleMe = resolve;
        });
      }
      if (target.endsWith("/api/v2/auth/login")) {
        return Promise.resolve(
          jsonResponse({
            access_token: "fresh_token_2",
            token_type: "Bearer",
            expires_in_seconds: 28800,
            user: {
              user_id: "usr_new",
              username: "new_operator",
              email: "new@plant.local",
              role: "OPERATOR",
            },
          })
        );
      }
      throw new Error(`Unexpected URL: ${target}`);
    });

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(resolveStaleMe).toBeDefined();
    });

    await act(async () => {
      await latestCtx.login("new_operator", "new-password-123");
    });

    await act(async () => {
      resolveStaleMe(
        jsonResponse({
          status: "authenticated",
          user_id: "usr_old",
          username: "old_viewer",
          role: "VIEWER",
        })
      );
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("new_operator");
    expect(screen.getByTestId("role")).toHaveTextContent("OPERATOR");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("fresh_token_2");
    expect(getAuthToken()).toBe("fresh_token_2");
  });

  it("18. late /auth/me 401 response arriving after newer login does not invalidate new token", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "stale_expired_token");

    let resolveStaleMe!: (res: Response) => void;
    global.fetch = vi.fn().mockImplementation((url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return new Promise<Response>((resolve) => {
          resolveStaleMe = resolve;
        });
      }
      if (target.endsWith("/api/v2/auth/login")) {
        return Promise.resolve(
          jsonResponse({
            access_token: "valid_new_token",
            token_type: "Bearer",
            expires_in_seconds: 28800,
            user: {
              user_id: "usr_new_2",
              username: "fresh_admin",
              email: "admin@plant.local",
              role: "ADMIN",
            },
          })
        );
      }
      throw new Error(`Unexpected URL: ${target}`);
    });

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(resolveStaleMe).toBeDefined();
    });

    await act(async () => {
      await latestCtx.login("fresh_admin", "valid-admin-pass");
    });

    await act(async () => {
      resolveStaleMe(jsonResponse({ detail: "Expired stale token" }, 401));
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("fresh_admin");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("valid_new_token");
    expect(getAuthToken()).toBe("valid_new_token");
  });

  it("19. overlapping hydration attempts ignore stale response and apply latest attempt", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "overlap_token");

    const resolvers: Array<(res: Response) => void> = [];
    global.fetch = vi.fn().mockImplementation(() => {
      return new Promise<Response>((resolve) => {
        resolvers.push(resolve);
      });
    });

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(resolvers.length).toBe(1);
    });

    let retryPromise!: Promise<void>;
    act(() => {
      retryPromise = latestCtx.retryHydration();
    });

    await waitFor(() => {
      expect(resolvers.length).toBe(2);
    });

    // Stale first attempt fails with 401; must NOT invalidate or clear storage
    await act(async () => {
      resolvers[0](jsonResponse({ detail: "Stale 401" }, 401));
    });

    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("overlap_token");
    expect(screen.getByTestId("hydrating")).toHaveTextContent("true");

    // Latest second attempt succeeds
    await act(async () => {
      resolvers[1](
        jsonResponse({
          status: "authenticated",
          user_id: "usr_latest",
          username: "latest_user",
          role: "MAINTAINER",
        })
      );
      await retryPromise;
    });

    expect(screen.getByTestId("hydrating")).toHaveTextContent("false");
    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("latest_user");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("overlap_token");
  });

  it("20. HTTP 503 during hydration preserves stored token, surfaces sessionError, and recovers on retry", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "token_503_keep");

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse({ detail: "Service temporarily unavailable" }, 503))
      .mockResolvedValueOnce(
        jsonResponse({
          status: "authenticated",
          user_id: "usr_503",
          username: "recovered_op",
          role: "OPERATOR",
        })
      );
    global.fetch = fetchMock;

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("hydrating")).toHaveTextContent("false");
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(screen.getByTestId("session-error")).toHaveTextContent("Service temporarily unavailable");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("token_503_keep");
    expect(getAuthToken()).toBe("token_503_keep");

    await act(async () => {
      await latestCtx.retryHydration();
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("true");
    expect(screen.getByTestId("username")).toHaveTextContent("recovered_op");
    expect(screen.getByTestId("session-error")).toHaveTextContent("none");
  });

  it("21. rejects malformed login and /auth/me payloads without establishing a session", async () => {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, "token_bad_me");

    global.fetch = vi.fn().mockImplementation(async (url: RequestInfo | URL) => {
      const target = String(url);
      if (target.endsWith("/api/v2/auth/me")) {
        return jsonResponse({
          status: "unauthenticated",
          user_id: "usr_1",
          username: "bad_me",
          role: "ADMIN",
        });
      }
      if (target.endsWith("/api/v2/auth/login")) {
        return jsonResponse({
          access_token: "tok_bad_role",
          token_type: "Bearer",
          user: {
            user_id: "usr_x",
            username: "bad_role_user",
            role: "SUPERUSER",
          },
        });
      }
      throw new Error(`Unexpected URL: ${target}`);
    });

    let latestCtx!: AuthContextValue;
    render(
      <AuthProvider>
        <TestConsumer
          onAuth={(ctx) => {
            latestCtx = ctx;
          }}
        />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId("hydrating")).toHaveTextContent("false");
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(screen.getByTestId("session-error")).not.toHaveTextContent("none");

    await act(async () => {
      await expect(latestCtx.login("bad_role_user", "password")).rejects.toThrow(
        "Login response user has unrecognized role."
      );
    });

    expect(screen.getByTestId("authenticated")).toHaveTextContent("false");
    expect(window.sessionStorage.getItem(AUTH_STORAGE_KEY)).toBe("token_bad_me");
  });
});
