"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  ApiError,
  fetchCurrentUser,
  getAuthToken,
  loginUser,
  logoutUser,
  setAuthToken,
} from "@/lib/api";

export const AUTH_STORAGE_KEY = "auth_token";

export type UserRole = "ADMIN" | "MAINTAINER" | "OPERATOR" | "VIEWER";

const VALID_ROLES = new Set<UserRole>(["ADMIN", "MAINTAINER", "OPERATOR", "VIEWER"]);

/**
 * Mirrors backend ROLE_HIERARCHY in src/security/auth.py.
 * Presentation-only convenience check; backend RBAC remains authoritative.
 */
export const ROLE_HIERARCHY: Record<UserRole, number> = {
  VIEWER: 1,
  OPERATOR: 2,
  MAINTAINER: 3,
  ADMIN: 4,
};

export interface AuthenticatedUser {
  user_id: string;
  username: string;
  role: UserRole;
  email?: string;
  expires_at?: number;
}

export interface AuthContextValue {
  user: AuthenticatedUser | null;
  token: string | null;
  isHydrating: boolean;
  isAuthenticated: boolean;
  sessionError: string | null;
  login: (username: string, password: string) => Promise<AuthenticatedUser>;
  logout: () => Promise<void>;
  retryHydration: () => Promise<void>;
  invalidateSession: () => void;
  handleApiError: (error: unknown) => void;
  hasRole: (requiredRole: UserRole) => boolean;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isValidRole(value: unknown): value is UserRole {
  return typeof value === "string" && VALID_ROLES.has(value as UserRole);
}

function readStoredToken(): string | null {
  if (typeof window === "undefined") return null;
  try {
    const val = window.sessionStorage.getItem(AUTH_STORAGE_KEY);
    return val && val.trim().length > 0 ? val : null;
  } catch {
    return null;
  }
}

function writeStoredToken(token: string): void {
  if (typeof window === "undefined") return;
  try {
    window.sessionStorage.setItem(AUTH_STORAGE_KEY, token);
  } catch {
    // Ignore storage quota/security exceptions in restricted environments
  }
}

function clearStoredToken(): void {
  if (typeof window === "undefined") return;
  try {
    window.sessionStorage.removeItem(AUTH_STORAGE_KEY);
  } catch {
    // Ignore storage exceptions
  }
}

/**
 * Validates POST /api/v2/auth/login response against backend LoginResponse schema:
 * { access_token, token_type, expires_in_seconds, user: { user_id, username, email, role } }
 */
function validateLoginResponse(data: unknown): { token: string; user: AuthenticatedUser } {
  if (!isRecord(data)) {
    throw new Error("Invalid login response format.");
  }

  const accessToken = data.access_token;
  if (typeof accessToken !== "string" || accessToken.trim().length === 0) {
    throw new Error("Login response missing valid access_token.");
  }

  if (data.token_type !== undefined) {
    if (typeof data.token_type !== "string" || data.token_type.toLowerCase() !== "bearer") {
      throw new Error("Unsupported token_type in login response.");
    }
  }

  const rawUser = data.user;
  if (!isRecord(rawUser)) {
    throw new Error("Login response missing user profile.");
  }

  if (typeof rawUser.user_id !== "string" || rawUser.user_id.trim().length === 0) {
    throw new Error("Login response user missing valid user_id.");
  }

  if (typeof rawUser.username !== "string" || rawUser.username.trim().length === 0) {
    throw new Error("Login response user missing valid username.");
  }

  if (!isValidRole(rawUser.role)) {
    throw new Error("Login response user has unrecognized role.");
  }

  const user: AuthenticatedUser = {
    user_id: rawUser.user_id,
    username: rawUser.username,
    role: rawUser.role,
    ...(typeof rawUser.email === "string" ? { email: rawUser.email } : {}),
  };

  return { token: accessToken, user };
}

/**
 * Validates GET /api/v2/auth/me response against backend schema:
 * { status: "authenticated", user_id, username, role, expires_at }
 */
function validateMeResponse(data: unknown): AuthenticatedUser {
  if (!isRecord(data)) {
    throw new Error("Invalid session verification response format.");
  }

  if (data.status !== "authenticated") {
    throw new Error("Session verification response did not confirm authentication.");
  }

  if (typeof data.user_id !== "string" || data.user_id.trim().length === 0) {
    throw new Error("Session verification response missing valid user_id.");
  }

  if (typeof data.username !== "string" || data.username.trim().length === 0) {
    throw new Error("Session verification response missing valid username.");
  }

  if (!isValidRole(data.role)) {
    throw new Error("Session verification response contains unrecognized role.");
  }

  return {
    user_id: data.user_id,
    username: data.username,
    role: data.role,
    ...(typeof data.expires_at === "number" && Number.isFinite(data.expires_at)
      ? { expires_at: data.expires_at }
      : {}),
  };
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<AuthenticatedUser | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [isHydrating, setIsHydrating] = useState<boolean>(true);
  const [sessionError, setSessionError] = useState<string | null>(null);

  const mountedRef = useRef<boolean>(true);
  const hydrationSeqRef = useRef<number>(0);
  const sessionSeqRef = useRef<number>(0);
  const logoutInFlightRef = useRef<Promise<void> | null>(null);
  const tokenRef = useRef<string | null>(null);
  const userRef = useRef<AuthenticatedUser | null>(null);

  const commitSessionState = useCallback(
    (nextToken: string | null, nextUser: AuthenticatedUser | null, nextError: string | null) => {
      tokenRef.current = nextToken;
      userRef.current = nextUser;
      setAuthToken(nextToken);

      if (!mountedRef.current) return;
      setToken(nextToken);
      setUser(nextUser);
      setSessionError(nextError);
    },
    []
  );

  /**
   * Idempotent session invalidation for expired/revoked bearer tokens (HTTP 401 on protected calls).
   * Repeated concurrent calls collapse into a single state/storage cleanup.
   */
  const invalidateSession = useCallback(() => {
    const hadSession =
      tokenRef.current !== null ||
      userRef.current !== null ||
      getAuthToken() !== null ||
      readStoredToken() !== null;

    if (!hadSession) {
      return;
    }

    sessionSeqRef.current += 1;
    hydrationSeqRef.current += 1;
    logoutInFlightRef.current = null;
    clearStoredToken();
    commitSessionState(null, null, null);
    if (mountedRef.current) {
      setIsHydrating(false);
    }
  }, [commitSessionState]);

  const hydrateSession = useCallback(async () => {
    const requestId = ++hydrationSeqRef.current;

    if (mountedRef.current) {
      setIsHydrating(true);
      setSessionError(null);
    }

    const storedToken = readStoredToken();
    if (!storedToken) {
      clearStoredToken();
      commitSessionState(null, null, null);
      if (mountedRef.current && requestId === hydrationSeqRef.current) {
        setIsHydrating(false);
      }
      return;
    }

    setAuthToken(storedToken);
    tokenRef.current = storedToken;
    if (mountedRef.current && requestId === hydrationSeqRef.current) {
      setToken(storedToken);
    }

    try {
      const mePayload = await fetchCurrentUser(storedToken);
      if (!mountedRef.current || requestId !== hydrationSeqRef.current) {
        return;
      }

      const verifiedUser = validateMeResponse(mePayload);
      commitSessionState(storedToken, verifiedUser, null);
    } catch (err: unknown) {
      if (!mountedRef.current || requestId !== hydrationSeqRef.current) {
        return;
      }

      if (err instanceof ApiError && err.status === 401) {
        invalidateSession();
      } else {
        // Recoverable network/server/validation failure: preserve stored token for retry.
        const detail =
          err instanceof Error && err.message
            ? err.message
            : "Unable to verify session with the backend service.";
        commitSessionState(storedToken, null, detail);
      }
    } finally {
      if (mountedRef.current && requestId === hydrationSeqRef.current) {
        setIsHydrating(false);
      }
    }
  }, [commitSessionState, invalidateSession]);

  useEffect(() => {
    mountedRef.current = true;
    void hydrateSession();

    return () => {
      mountedRef.current = false;
      hydrationSeqRef.current += 1;
    };
  }, [hydrateSession]);

  const login = useCallback(
    async (username: string, password: string): Promise<AuthenticatedUser> => {
      const response = await loginUser(username, password);
      const { token: accessToken, user: authenticatedUser } = validateLoginResponse(response);

      sessionSeqRef.current += 1;
      hydrationSeqRef.current += 1;
      logoutInFlightRef.current = null;
      writeStoredToken(accessToken);
      commitSessionState(accessToken, authenticatedUser, null);
      if (mountedRef.current) {
        setIsHydrating(false);
      }

      return authenticatedUser;
    },
    [commitSessionState]
  );

  const logout = useCallback(async (): Promise<void> => {
    if (logoutInFlightRef.current) {
      return logoutInFlightRef.current;
    }

    // Invalidate any pending hydration immediately before awaiting backend logout.
    hydrationSeqRef.current += 1;
    const logoutSeq = ++sessionSeqRef.current;
    const activeToken = tokenRef.current ?? getAuthToken() ?? readStoredToken();

    if (mountedRef.current) {
      setIsHydrating(false);
    }

    const performLogout = async () => {
      try {
        if (activeToken) {
          await logoutUser(activeToken);
        }
      } catch {
        // Local session cleanup must still succeed even if backend revocation fails.
      } finally {
        // Only clear local session if no newer login/session mutation occurred while logout was in flight.
        if (logoutSeq === sessionSeqRef.current) {
          clearStoredToken();
          commitSessionState(null, null, null);
          if (mountedRef.current) {
            setIsHydrating(false);
          }
          logoutInFlightRef.current = null;
        }
      }
    };

    const promise = performLogout();
    logoutInFlightRef.current = promise;
    return promise;
  }, [commitSessionState]);

  const retryHydration = useCallback(async (): Promise<void> => {
    await hydrateSession();
  }, [hydrateSession]);

  const handleApiError = useCallback(
    (error: unknown) => {
      if (error instanceof ApiError && error.status === 401) {
        invalidateSession();
      }
      // HTTP 403 Forbidden and other errors must never invalidate the authenticated session.
    },
    [invalidateSession]
  );

  const hasRole = useCallback(
    (requiredRole: UserRole): boolean => {
      if (!user) return false;
      return (ROLE_HIERARCHY[user.role] ?? 0) >= (ROLE_HIERARCHY[requiredRole] ?? 0);
    },
    [user]
  );

  const isAuthenticated = Boolean(user && token);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      token,
      isHydrating,
      isAuthenticated,
      sessionError,
      login,
      logout,
      retryHydration,
      invalidateSession,
      handleApiError,
      hasRole,
    }),
    [
      user,
      token,
      isHydrating,
      isAuthenticated,
      sessionError,
      login,
      logout,
      retryHydration,
      invalidateSession,
      handleApiError,
      hasRole,
    ]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within an AuthProvider.");
  }
  return ctx;
}
