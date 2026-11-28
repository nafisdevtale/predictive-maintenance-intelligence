"use client";

import React, { useRef, useState } from "react";
import { LogOut, Shield, UserCheck } from "lucide-react";
import { useAuth, type UserRole } from "@/context/AuthContext";

const ROLE_BADGE_STYLES: Record<UserRole, string> = {
  ADMIN: "bg-rose-50 text-rose-700 border-rose-200",
  MAINTAINER: "bg-amber-50 text-amber-700 border-amber-200",
  OPERATOR: "bg-emerald-50 text-emerald-700 border-emerald-200",
  VIEWER: "bg-slate-100 text-slate-700 border-slate-200",
};

export function UserNav() {
  const { user, isAuthenticated, logout } = useAuth();
  const [isLoggingOut, setIsLoggingOut] = useState(false);
  const logoutLockRef = useRef(false);

  if (!isAuthenticated || !user) {
    return null;
  }

  const handleLogout = async () => {
    if (logoutLockRef.current || isLoggingOut) {
      return;
    }

    logoutLockRef.current = true;
    setIsLoggingOut(true);
    try {
      await logout();
    } catch {
      // AuthContext.logout clears local state in its finally block.
    } finally {
      logoutLockRef.current = false;
      setIsLoggingOut(false);
    }
  };

  return (
    <div className="flex items-center gap-2.5" data-testid="user-nav">
      <div className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-slate-50 border border-slate-200 text-xs">
        <UserCheck className="w-3.5 h-3.5 text-indigo-600 flex-shrink-0" />
        <span className="font-semibold text-slate-800" data-testid="user-nav-username">
          {user.username}
        </span>
        <span
          className={`inline-flex items-center gap-1 text-[10px] font-mono font-semibold px-1.5 py-0.5 rounded border ${
            ROLE_BADGE_STYLES[user.role]
          }`}
          data-testid="user-nav-role"
        >
          <Shield className="w-2.5 h-2.5" />
          {user.role}
        </span>
      </div>

      <button
        type="button"
        onClick={handleLogout}
        disabled={isLoggingOut}
        className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-600 hover:text-rose-700 hover:bg-rose-50 rounded-md border border-slate-200 hover:border-rose-200 transition disabled:opacity-50 disabled:cursor-not-allowed"
        title="Sign out"
      >
        <LogOut className="w-3.5 h-3.5" />
        <span>{isLoggingOut ? "Signing out..." : "Sign Out"}</span>
      </button>
    </div>
  );
}
