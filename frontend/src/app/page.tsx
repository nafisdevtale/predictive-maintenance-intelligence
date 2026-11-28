"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  checkBackendHealth,
  fetchOverviewData,
  fetchModelMetrics,
  fetchStatistics,
  fetchV2PlatformConfig,
  OverviewResponse,
  MetricsResponse,
  StatisticsResponse,
  SimulatorStepResult,
  V2ConfigResponse,
} from "@/lib/api";
import {
  LayoutDashboard,
  Layers,
  Activity,
  Stethoscope,
  Cpu,
  Database,
  Radio,
  RefreshCw,
  Menu,
  X,
  AlertTriangle,
  Loader2,
} from "lucide-react";
import { useAuth } from "@/context/AuthContext";
import { LoginModal } from "@/components/LoginModal";
import { UserNav } from "@/components/UserNav";
import { CompactSafetyDisclosure, ApiDisconnectedAlert } from "@/components/Disclaimers";
import { OverviewView } from "@/components/OverviewView";
import { AssetsView } from "@/components/AssetsView";
import { MonitoringView } from "@/components/MonitoringView";
import { DiagnosticsView } from "@/components/DiagnosticsView";
import { IntelligenceView } from "@/components/IntelligenceView";
import { DataAuditView } from "@/components/DataAuditView";
import { SimulatorView } from "@/components/SimulatorView";

type ViewTab =
  | "overview"
  | "assets"
  | "monitoring"
  | "diagnostics"
  | "intelligence"
  | "data-audit"
  | "simulator";

interface NavItem {
  id: ViewTab;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  description: string;
  badge?: string;
}

export default function Home() {
  const {
    isHydrating,
    isAuthenticated,
    sessionError,
    retryHydration,
    logout,
    handleApiError,
  } = useAuth();

  const [activeTab, setActiveTab] = useState<ViewTab>("overview");
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);
  const [apiConnected, setApiConnected] = useState<boolean | null>(null);

  // Global Multi-Dataset Track State
  const [activeTrack, setActiveTrack] = useState<"ai4i" | "cwru" | "live" | "operational">("ai4i");
  const [activeTask, setActiveTask] = useState<string>("ai4i_machine_failure_classification");

  // Cached API data
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [statistics, setStatistics] = useState<StatisticsResponse | null>(null);
  const [v2Config, setV2Config] = useState<V2ConfigResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);

  // Session-wide streaming telemetry history
  const [sessionReadings, setSessionReadings] = useState<SimulatorStepResult[]>([]);

  const handleTrackChange = (track: "ai4i" | "cwru" | "live" | "operational") => {
    setActiveTrack(track);
    if (track === "ai4i") {
      setActiveTask("ai4i_machine_failure_classification");
    } else if (track === "cwru") {
      setActiveTask("cwru_bearing_fault_4class");
    } else {
      setActiveTask("operational_anomaly_detection");
    }
  };

  const loadAllData = useCallback(async () => {
    if (!isAuthenticated) {
      return;
    }

    setLoading(true);
    try {
      await checkBackendHealth();
      setApiConnected(true);

      const results = await Promise.allSettled([
        fetchOverviewData(),
        fetchModelMetrics(),
        fetchStatistics(),
        fetchV2PlatformConfig(),
      ]);

      const unauthorized = results.find(
        (r): r is PromiseRejectedResult =>
          r.status === "rejected" && r.reason instanceof ApiError && r.reason.status === 401
      );
      if (unauthorized) {
        handleApiError(unauthorized.reason);
        return;
      }

      setOverview(results[0].status === "fulfilled" ? results[0].value : null);
      setMetrics(results[1].status === "fulfilled" ? results[1].value : null);
      setStatistics(results[2].status === "fulfilled" ? results[2].value : null);
      setV2Config(results[3].status === "fulfilled" ? results[3].value : null);
    } catch {
      setApiConnected(false);
    } finally {
      setLoading(false);
    }
  }, [handleApiError, isAuthenticated]);

  useEffect(() => {
    if (isHydrating) {
      return;
    }

    if (!isAuthenticated) {
      setOverview(null);
      setMetrics(null);
      setStatistics(null);
      setV2Config(null);
      setSessionReadings([]);
      setApiConnected(null);
      setLoading(false);
      return;
    }

    void loadAllData();
  }, [isHydrating, isAuthenticated, loadAllData]);

  const handleSessionReadingAdded = (newStep: SimulatorStepResult) => {
    setSessionReadings((prev) => [newStep, ...prev]);
  };

  const decisionThreshold = overview?.selected_model.decision_threshold ?? 0.31;

  const navItems: NavItem[] = [
    {
      id: "overview",
      label: "Overview",
      icon: LayoutDashboard,
      description: "Fleet health, active alerts, and multi-track operational summaries",
    },
    {
      id: "assets",
      label: "Assets",
      icon: Layers,
      description: "Equipment classes, physical specifications, and nominal parameters",
    },
    {
      id: "monitoring",
      label: "Monitoring",
      icon: Activity,
      description: "Sensor telemetry trends, thermodynamic ΔT, and vibration profiles",
    },
    {
      id: "diagnostics",
      label: "Diagnostics",
      icon: Stethoscope,
      description: "Condition assessment, physical fault checks, and CWRU bearing diagnosis",
    },
    {
      id: "intelligence",
      label: "Intelligence",
      icon: Cpu,
      description: "Model evaluation, decision boundaries, and statistical hypothesis testing",
    },
    {
      id: "data-audit",
      label: "Data & Audit",
      icon: Database,
      description: "Dataset provenance, academic attribution, and certified CSV export",
      badge: sessionReadings.length > 0 ? `${sessionReadings.length}` : undefined,
    },
    {
      id: "simulator",
      label: "Development Simulator",
      icon: Radio,
      description: "Stateless stochastic telemetry stream generator for testbed validation",
    },
  ];

  const currentNav = navItems.find((n) => n.id === activeTab) || navItems[0];
  const cwruResearchGated = v2Config?.research_gating.cwru_research_enabled === false;

  if (isHydrating) {
    return (
      <div
        className="min-h-screen bg-slate-900 flex flex-col items-center justify-center p-6 text-slate-200"
        data-testid="auth-hydrating"
      >
        <div className="bg-slate-950 border border-slate-800 rounded-2xl p-8 max-w-sm w-full text-center space-y-3 shadow-2xl">
          <Loader2 className="w-8 h-8 text-indigo-400 animate-spin mx-auto" />
          <h1 className="text-sm font-bold text-white uppercase tracking-wide">
            Verifying Session
          </h1>
          <p className="text-xs text-slate-400">
            Checking active operator credentials with the backend service...
          </p>
        </div>
      </div>
    );
  }

  if (sessionError) {
    return (
      <div
        className="min-h-screen bg-slate-900 flex flex-col items-center justify-center p-6"
        data-testid="auth-session-error"
      >
        <div className="bg-white border border-slate-200 rounded-2xl p-6 max-w-md w-full space-y-4 shadow-2xl">
          <div className="flex items-start gap-3">
            <div className="p-2 rounded-lg bg-amber-50 border border-amber-200 text-amber-600 flex-shrink-0">
              <AlertTriangle className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-sm font-bold text-slate-900">
                Session Verification Unavailable
              </h1>
              <p className="text-xs text-slate-600 mt-1">{sessionError}</p>
            </div>
          </div>

          <div className="flex items-center gap-2.5 pt-2">
            <button
              type="button"
              onClick={() => void retryHydration()}
              className="flex-1 inline-flex items-center justify-center gap-1.5 px-4 py-2 bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold rounded-lg transition"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Retry Verification</span>
            </button>
            <button
              type="button"
              onClick={() => void logout()}
              className="px-4 py-2 bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold rounded-lg transition"
            >
              Sign Out
            </button>
          </div>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return <LoginModal />;
  }

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col md:flex-row font-sans text-slate-900">
      {/* Sidebar for Desktop */}
      <aside className="hidden md:flex flex-col w-64 bg-slate-900 border-r border-slate-800 text-slate-300 flex-shrink-0">
        {/* Brand / Logo */}
        <div className="p-4 border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-indigo-600 text-white font-bold flex items-center justify-center shadow">
              PM
            </div>
            <div>
              <h1 className="text-xs font-bold text-white tracking-wide uppercase">
                Predictive Maintenance
              </h1>
              <p className="text-[10px] text-slate-400 font-medium">Multi-Track Intelligence</p>
            </div>
          </div>
        </div>

        {/* Global Track Selector */}
        <div className="p-3 border-b border-slate-800">
          <span className="text-[10px] font-semibold text-slate-400 uppercase tracking-wider block mb-2 px-1">
            Active Dataset Track
          </span>
          <div className="space-y-1.5">
            <button
              onClick={() => handleTrackChange("ai4i")}
              className={`w-full flex items-center justify-between p-2 rounded-lg text-xs font-medium transition text-left ${
                activeTrack === "ai4i"
                  ? "bg-indigo-600 text-white font-semibold shadow-xs"
                  : "bg-slate-800/70 text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <div>
                <span className="block font-bold">AI4I Machine Failure</span>
                <span className="text-[10px] opacity-75">Production Track (6 Feat)</span>
              </div>
              <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-black/20 text-white uppercase">
                Prod
              </span>
            </button>

            <button
              onClick={() => handleTrackChange("cwru")}
              className={`w-full flex items-center justify-between p-2 rounded-lg text-xs font-medium transition text-left ${
                activeTrack === "cwru"
                  ? "bg-amber-600 text-white font-semibold shadow-xs"
                  : "bg-slate-800/70 text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <div>
                <span className="block font-bold">CWRU Bearing Fault</span>
                <span className="text-[10px] opacity-75">Research Track (16 Feat)</span>
              </div>
              <span className={`text-[9px] font-mono px-1.5 py-0.5 rounded uppercase ${
                cwruResearchGated ? "bg-amber-950 text-amber-200" : "bg-black/20 text-white"
              }`}>
                {cwruResearchGated ? "Gated" : "Active"}
              </span>
            </button>
          </div>
        </div>

        {/* Navigation Items */}
        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs font-medium transition group ${
                  isActive
                    ? "bg-indigo-600 text-white font-semibold shadow-sm"
                    : "text-slate-300 hover:text-white hover:bg-slate-800/80"
                }`}
              >
                <div className="flex items-center gap-2.5">
                  <Icon
                    className={`w-4 h-4 transition ${
                      isActive ? "text-white" : "text-slate-400 group-hover:text-slate-200"
                    }`}
                  />
                  <span>{item.label}</span>
                </div>
                {item.badge && (
                  <span
                    className={`text-[10px] px-1.5 py-0.2 rounded-full font-mono ${
                      isActive ? "bg-white/20 text-white" : "bg-slate-800 text-slate-300"
                    }`}
                  >
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Sidebar System Footer */}
        <div className="p-3 border-t border-slate-800 text-[11px] space-y-2 bg-slate-950/50">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">Backend API</span>
            <span className="flex items-center gap-1.5 font-medium">
              <span
                className={`w-2 h-2 rounded-full ${
                  apiConnected === true
                    ? "bg-emerald-400"
                    : apiConnected === false
                    ? "bg-rose-400"
                    : "bg-amber-400 animate-pulse"
                }`}
              />
              <span className={apiConnected === true ? "text-emerald-400" : "text-slate-400"}>
                {apiConnected === true ? "v2.0 Online" : apiConnected === false ? "Offline" : "Connecting"}
              </span>
            </span>
          </div>

          <div className="flex items-center justify-between text-slate-400">
            <span>Active Model</span>
            <span className="font-mono text-slate-300 text-[10px]">
              {activeTrack === "ai4i" ? "ai4i_rf_prod" : activeTask === "cwru_bearing_fault_4class" ? "cwru_4c_rf" : "cwru_3c_rf"}
            </span>
          </div>

          <div className="pt-2 border-t border-slate-800/60 flex items-center justify-between text-[10px] text-slate-500 font-mono">
            <span>{activeTrack === "ai4i" ? "UCI AI4I 2020" : "CWRU Loparo 2003"}</span>
            <span>{activeTrack === "ai4i" ? "CC BY 4.0" : "Research Only"}</span>
          </div>
        </div>
      </aside>

      {/* Mobile Top Bar */}
      <div className="md:hidden bg-slate-900 border-b border-slate-800 text-white p-4 flex items-center justify-between sticky top-0 z-50">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-indigo-600 text-white font-bold flex items-center justify-center text-xs shadow">
            PM
          </div>
          <div>
            <h1 className="text-xs font-bold tracking-wide">Predictive Maintenance</h1>
            <p className="text-[10px] text-slate-400">
              {activeTrack === "ai4i" ? "AI4I Track" : "CWRU Track"} &middot; {currentNav.label}
            </p>
          </div>
        </div>

        <button
          onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
          className="p-1.5 rounded-lg bg-slate-800 text-slate-300 hover:text-white"
        >
          {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
        </button>
      </div>

      {/* Mobile Dropdown Menu */}
      {mobileMenuOpen && (
        <div className="md:hidden bg-slate-900 border-b border-slate-800 px-4 py-3 space-y-2 text-xs">
          {/* Mobile Track Selector */}
          <div className="grid grid-cols-2 gap-2 pb-2 border-b border-slate-800">
            <button
              onClick={() => handleTrackChange("ai4i")}
              className={`p-2 rounded font-semibold text-center ${
                activeTrack === "ai4i" ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-400"
              }`}
            >
              AI4I Telemetry
            </button>
            <button
              onClick={() => handleTrackChange("cwru")}
              className={`p-2 rounded font-semibold text-center ${
                activeTrack === "cwru" ? "bg-amber-600 text-white" : "bg-slate-800 text-slate-400"
              }`}
            >
              CWRU Vibration
            </button>
          </div>

          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => {
                  setActiveTab(item.id);
                  setMobileMenuOpen(false);
                }}
                className={`w-full flex items-center justify-between px-3 py-2 rounded-lg font-medium transition ${
                  isActive ? "bg-indigo-600 text-white font-semibold" : "text-slate-300 hover:bg-slate-800"
                }`}
              >
                <div className="flex items-center gap-2">
                  <Icon className="w-4 h-4" />
                  <span>{item.label}</span>
                </div>
                {item.badge && (
                  <span className="text-[10px] px-1.5 py-0.2 rounded-full font-mono bg-slate-800 text-slate-300">
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0 overflow-y-auto">
        {/* Top Header Bar */}
        <header className="bg-white border-b border-slate-200 px-6 py-4 flex items-center justify-between gap-4 sticky top-0 z-40 shadow-xs">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-base font-bold text-slate-900">{currentNav.label}</h2>
              <span className={`text-[10px] font-mono font-semibold px-2 py-0.5 rounded border hidden sm:inline-block ${
                activeTrack === "ai4i"
                  ? "bg-indigo-50 text-indigo-700 border-indigo-200"
                  : "bg-amber-50 text-amber-700 border-amber-200"
              }`}>
                Track: {activeTrack === "ai4i" ? "AI4I Milling" : "CWRU Bearing"}
              </span>
            </div>
            <p className="text-xs text-slate-500 mt-0.5">{currentNav.description}</p>
          </div>

          <div className="flex items-center gap-3">
            <div className="hidden sm:flex items-center gap-2 text-xs text-slate-600 bg-slate-50 px-2.5 py-1 rounded-md border border-slate-200">
              <span
                className={`w-2 h-2 rounded-full ${
                  apiConnected === true ? "bg-emerald-500" : "bg-rose-500"
                }`}
              />
              <span className="font-medium">
                {apiConnected === true
                  ? `Service Online (${activeTrack === "ai4i" ? "AI4I RF-v1.0" : "CWRU RF-v1.0"})`
                  : "Service Offline"}
              </span>
            </div>

            <button
              onClick={loadAllData}
              className="p-1.5 text-slate-500 hover:text-slate-900 rounded-md hover:bg-slate-100 transition border border-slate-200"
              title="Refresh Data"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin text-indigo-600" : ""}`} />
            </button>

            <UserNav />
          </div>
        </header>

        {/* View Body */}
        <main className="flex-1 p-4 sm:p-6 lg:p-8 space-y-5 max-w-7xl w-full mx-auto">
          {/* Persistent Compact Safety Disclosure */}
          <CompactSafetyDisclosure />

          {/* Connection Alert if backend is down */}
          {apiConnected === false && <ApiDisconnectedAlert onRetry={loadAllData} />}

          {/* Active View Router */}
          {activeTab === "overview" && (
            <OverviewView
              data={overview}
              loading={loading}
              sessionReadings={sessionReadings}
              onNavigateToSimulator={() => setActiveTab("simulator")}
              activeTrack={activeTrack}
              onTrackChange={handleTrackChange}
              v2Config={v2Config}
            />
          )}

          {activeTab === "assets" && (
            <AssetsView
              overview={overview}
              activeTrack={activeTrack}
              onTrackChange={handleTrackChange}
            />
          )}

          {activeTab === "monitoring" && (
            <MonitoringView
              sessionReadings={sessionReadings}
              onNavigateToSimulator={() => setActiveTab("simulator")}
              activeTrack={activeTrack}
              onTrackChange={handleTrackChange}
            />
          )}

          {activeTab === "diagnostics" && (
            <DiagnosticsView
              overview={overview}
              activeTrack={activeTrack}
              activeTask={activeTask}
              onTrackChange={handleTrackChange}
              onTaskChange={setActiveTask}
              cwruResearchEnabled={v2Config?.research_gating.cwru_research_enabled ?? false}
            />
          )}

          {activeTab === "intelligence" && (
            <IntelligenceView
              metrics={metrics}
              stats={statistics}
              loading={loading}
              activeTrack={activeTrack}
              onTrackChange={handleTrackChange}
            />
          )}

          {activeTab === "data-audit" && (
            <DataAuditView
              sessionReadings={sessionReadings}
              overview={overview}
              activeTrack={activeTrack}
              onTrackChange={handleTrackChange}
              v2Config={v2Config}
            />
          )}

          {activeTab === "simulator" && (
            <SimulatorView
              onSessionReadingAdded={handleSessionReadingAdded}
              decisionThreshold={decisionThreshold}
            />
          )}
        </main>

        {/* Clean Industrial Footer */}
        <footer className="bg-white border-t border-slate-200 py-4 px-6 text-center text-xs text-slate-500 mt-auto">
          <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
            <span>
              Predictive Maintenance Intelligence &middot; Unified Multi-Dataset Architecture (AI4I 2020 &amp; CWRU Bearing)
            </span>
            <div className="flex items-center gap-3 text-[11px] text-slate-400">
              <span className="font-mono">FastAPI Backend v2.0.0</span>
              <span>&middot;</span>
              <span>Next.js Frontend</span>
            </div>
          </div>
        </footer>
      </div>
    </div>
  );
}
