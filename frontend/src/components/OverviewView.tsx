"use client";

import React from "react";
import { OverviewResponse, SimulatorStepResult, V2ConfigResponse } from "@/lib/api";
import {
  Activity,
  Cpu,
  Layers,
  ShieldCheck,
  AlertTriangle,
  CheckCircle2,
  Gauge,
  Thermometer,
  Wrench,
  Clock,
  ArrowRight,
  Database,
  Radio,
  Zap,
} from "lucide-react";
import { ResponsiveContainer, PieChart, Pie, Cell, Tooltip, BarChart, Bar, XAxis, YAxis } from "recharts";

interface OverviewViewProps {
  data: OverviewResponse | null;
  loading: boolean;
  sessionReadings?: SimulatorStepResult[];
  onNavigateToSimulator?: () => void;
  activeTrack?: "ai4i" | "cwru" | "live" | "operational";
  onTrackChange?: (track: "ai4i" | "cwru" | "live" | "operational") => void;
  v2Config?: V2ConfigResponse | null;
}

export function OverviewView({
  data,
  loading,
  sessionReadings = [],
  onNavigateToSimulator,
  activeTrack = "ai4i",
  onTrackChange,
  v2Config,
}: OverviewViewProps) {
  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[360px] text-slate-500">
        <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-indigo-600 mb-3" />
        <p className="text-xs font-medium">Loading platform overview &amp; benchmark datasets...</p>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="p-8 bg-white border border-slate-200 rounded-xl text-center text-slate-600">
        <p className="text-sm font-medium">Overview data is currently unavailable.</p>
        <p className="text-xs text-slate-500 mt-1">Please ensure the backend API service is connected.</p>
      </div>
    );
  }

  // Distribution data from AI4I benchmark
  const classData = [
    { name: "Normal Operation", value: data.class_distribution.normal_count, color: "#10b981" },
    { name: "Failure Condition", value: data.class_distribution.failure_count, color: "#ef4444" },
  ];

  const variantData = Object.entries(data.quality_variants).map(([name, item]) => ({
    name: `Type ${name}`,
    count: item.count,
    pct: item.pct,
  }));

  // CWRU dataset stats (exact distribution from accepted cwru_features_v1.csv: 1,609 total windows)
  const cwruClassData = [
    { name: "Outer Race", value: 812, color: "#8b5cf6" },
    { name: "Inner Race", value: 348, color: "#f59e0b" },
    { name: "Ball Fault", value: 348, color: "#3b82f6" },
    { name: "Normal Health", value: 101, color: "#10b981" },
  ];

  const cwruLoadData = [
    { load: "0 HP (1797 RPM)", windows: 391 },
    { load: "1 HP (1772 RPM)", windows: 406 },
    { load: "2 HP (1750 RPM)", windows: 406 },
    { load: "3 HP (1730 RPM)", windows: 406 },
  ];

  // Session stats if available
  const hasSession = sessionReadings.length > 0;
  const recentSessionTicks = sessionReadings.slice(0, 6);
  const sessionAlertCount = sessionReadings.filter(
    (s) => s.prediction.status === "MAINTENANCE_REQUIRED"
  ).length;
  const sessionWarningCount = sessionReadings.filter(
    (s) => s.prediction.status === "ATTENTION_ADVISED"
  ).length;

  return (
    <div className="space-y-6">
      {/* Active Track Banner & Switcher */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className={`p-2.5 rounded-xl ${activeTrack === "ai4i" ? "bg-indigo-50 text-indigo-600" : "bg-amber-50 text-amber-600"}`}>
            <Database className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-base font-bold text-slate-900">
                {activeTrack === "ai4i" ? "AI4I Milling Telemetry Track" : "CWRU Bearing Vibration Track"}
              </h2>
              <span className={`text-[10px] font-semibold uppercase px-2 py-0.5 rounded border ${
                activeTrack === "ai4i"
                  ? "bg-emerald-100 text-emerald-800 border-emerald-200"
                  : "bg-amber-100 text-amber-800 border-amber-200"
              }`}>
                {activeTrack === "ai4i" ? "Production Track" : "Research Benchmark"}
              </span>
            </div>
            <p className="text-xs text-slate-500 mt-0.5">
              {activeTrack === "ai4i"
                ? "Synthetic milling machine telemetry benchmark reflecting real-world industrial condition monitoring."
                : "Drive-end accelerometer vibration signals from a 2 hp Reliance motor test rig with EDM-seeded bearing faults."}
            </p>
          </div>
        </div>

        <div className="flex items-center bg-slate-100 p-1 rounded-lg border border-slate-200 text-xs">
          <button
            type="button"
            onClick={() => onTrackChange && onTrackChange("ai4i")}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTrack === "ai4i" ? "bg-white text-indigo-700 shadow-xs font-semibold" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            AI4I Milling
          </button>
          <button
            type="button"
            onClick={() => onTrackChange && onTrackChange("cwru")}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTrack === "cwru" ? "bg-white text-amber-700 shadow-xs font-semibold" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            CWRU Bearing
          </button>
        </div>
      </div>

      {/* =====================================================================
          AI4I TRACK OVERVIEW
      ===================================================================== */}
      {activeTrack === "ai4i" && (
        <>
          {/* Top Operational KPI Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Fleet Records</span>
                <Layers className="w-4 h-4 text-indigo-500" />
              </div>
              <div className="mt-2">
                <div className="text-2xl font-bold text-slate-900">{data.total_observations.toLocaleString()}</div>
                <p className="text-[11px] text-slate-500 mt-0.5">Benchmark Milling Observations</p>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Benchmark Incidence</span>
                <Activity className="w-4 h-4 text-rose-500" />
              </div>
              <div className="mt-2">
                <div className="text-2xl font-bold text-rose-600">{data.class_distribution.failure_rate_pct}%</div>
                <p className="text-[11px] text-slate-500 mt-0.5">
                  {data.class_distribution.failure_count} total failure events (28:1 ratio)
                </p>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Active Model</span>
                <Cpu className="w-4 h-4 text-emerald-500" />
              </div>
              <div className="mt-2">
                <div className="text-2xl font-bold text-slate-900">{data.selected_model.model_name}</div>
                <p className="text-[11px] text-emerald-700 mt-0.5 font-medium">Selected via 5-Fold OOF PR-AUC</p>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Operating Cutoff</span>
                <ShieldCheck className="w-4 h-4 text-amber-500" />
              </div>
              <div className="mt-2">
                <div className="text-2xl font-bold text-amber-600">{data.selected_model.decision_threshold.toFixed(2)}</div>
                <p className="text-[11px] text-slate-500 mt-0.5">F2-Optimal Recall Threshold</p>
              </div>
            </div>
          </div>

          {/* Fleet Condition & Variant Distribution */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">Benchmark Class Distribution</h3>
                  <p className="text-[11px] text-slate-500">Empirical failure proportion across 10,000 observations</p>
                </div>
                <span className="text-[10px] font-mono font-medium px-2 py-0.5 bg-slate-100 text-slate-600 rounded">
                  96.6% / 3.4%
                </span>
              </div>
              <div className="h-52 mt-3">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={classData}
                      cx="50%"
                      cy="50%"
                      innerRadius={50}
                      outerRadius={75}
                      paddingAngle={4}
                      dataKey="value"
                      label={({ name, percent }) => `${name.split(" ")[0]} ${(percent * 100).toFixed(1)}%`}
                    >
                      {classData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">Product Quality Distribution</h3>
                  <p className="text-[11px] text-slate-500">Milling equipment variant proportions in dataset</p>
                </div>
                <span className="text-[10px] font-mono font-medium px-2 py-0.5 bg-slate-100 text-slate-600 rounded">
                  L: 60% | M: 30% | H: 10%
                </span>
              </div>
              <div className="h-52 mt-3">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={variantData}>
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      )}

      {/* =====================================================================
          CWRU TRACK OVERVIEW
      ===================================================================== */}
      {activeTrack === "cwru" && (
        <>
          {/* CWRU Top KPI Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Vibration Runs</span>
                <Radio className="w-4 h-4 text-amber-500" />
              </div>
              <div className="mt-2">
                <div className="text-2xl font-bold text-slate-900">56 Runs</div>
                <p className="text-[11px] text-slate-500 mt-0.5">6,752,438 Raw Samples (12 kHz)</p>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Feature Dataset</span>
                <Layers className="w-4 h-4 text-indigo-500" />
              </div>
              <div className="mt-2">
                <div className="text-2xl font-bold text-indigo-600">1,609 Windows</div>
                <p className="text-[11px] text-slate-500 mt-0.5">
                  16 Time-Freq Features (v1.0.0)
                </p>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Protocol A BalAcc</span>
                <ShieldCheck className="w-4 h-4 text-emerald-500" />
              </div>
              <div className="mt-2">
                <div className="text-2xl font-bold text-emerald-600">99.39%</div>
                <p className="text-[11px] text-slate-500 mt-0.5">Recording-Disjoint 4-Class RF</p>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Protocol B BalAcc</span>
                <AlertTriangle className="w-4 h-4 text-amber-500" />
              </div>
              <div className="mt-2">
                <div className="text-2xl font-bold text-amber-600">78.24%</div>
                <p className="text-[11px] text-slate-500 mt-0.5">Specimen-Disjoint 3-Class RF</p>
              </div>
            </div>
          </div>

          {/* CWRU Charts: Class & Operating Condition Distribution */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">CWRU Bearing Class Distribution</h3>
                  <p className="text-[11px] text-slate-500">Window counts across 1,609 observations (101 Normal, 1,508 Faults)</p>
                </div>
                <span className="text-[10px] font-mono font-medium px-2 py-0.5 bg-slate-100 text-slate-600 rounded">
                  4 Classes
                </span>
              </div>
              <div className="h-52 mt-3">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={cwruClassData}
                      cx="50%"
                      cy="50%"
                      innerRadius={50}
                      outerRadius={75}
                      paddingAngle={4}
                      dataKey="value"
                      label={({ name, value }) => `${name.split(" ")[0]} (${value})`}
                    >
                      {cwruClassData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">Operating Load Distribution</h3>
                  <p className="text-[11px] text-slate-500">Motor load conditions across 0 to 3 hp test runs</p>
                </div>
                <span className="text-[10px] font-mono font-medium px-2 py-0.5 bg-slate-100 text-slate-600 rounded">
                  Balanced (~400 windows/load)
                </span>
              </div>
              <div className="h-52 mt-3">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={cwruLoadData}>
                    <XAxis dataKey="load" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="windows" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      )}

      {/* Simulator Stream Section (If Available) */}
      {hasSession && (
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
          <div className="flex items-center justify-between pb-3 border-b border-slate-100">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Recent Simulated Telemetry Stream</h3>
              <p className="text-[11px] text-slate-500">Real-time simulation state from development testbed</p>
            </div>
            {onNavigateToSimulator && (
              <button
                type="button"
                onClick={onNavigateToSimulator}
                className="text-xs text-indigo-600 hover:text-indigo-700 font-semibold flex items-center gap-1"
              >
                <span>Open Simulator</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
            {recentSessionTicks.map((item, idx) => (
              <div key={idx} className="p-2.5 rounded-lg border border-slate-100 bg-slate-50 text-xs font-mono">
                <div className="flex justify-between text-[10px] text-slate-400">
                  <span>Tick #{item.metadata.tick}</span>
                  <span className={item.prediction.status === "MAINTENANCE_REQUIRED" ? "text-rose-600 font-bold" : "text-emerald-600"}>
                    {item.prediction.status === "MAINTENANCE_REQUIRED" ? "FAIL" : "OK"}
                  </span>
                </div>
                <div className="mt-1 text-slate-700 font-semibold">
                  {(item.prediction.estimated_anomaly_score * 100).toFixed(1)}% Score
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
