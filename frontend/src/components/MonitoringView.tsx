"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import {
  SimulatorStepResult,
  fetchAssetTelemetry,
  triggerTelemetrySimulation,
  AssetTelemetrySummary,
  formatApiError,
  isUnauthorizedError,
} from "@/lib/api";
import {
  Activity,
  Gauge,
  Zap,
  Wrench,
  Clock,
  ArrowRight,
  TrendingUp,
  Radio,
  BarChart2,
  Info,
  Play,
  AlertTriangle,
  CheckCircle2,
  RefreshCw,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ReferenceLine,
} from "recharts";

interface MonitoringViewProps {
  sessionReadings: SimulatorStepResult[];
  onNavigateToSimulator?: () => void;
  activeTrack?: "ai4i" | "cwru" | "live" | "operational";
  onTrackChange?: (track: "ai4i" | "cwru" | "live" | "operational") => void;
}

export function MonitoringView({
  sessionReadings,
  onNavigateToSimulator,
  activeTrack = "ai4i",
  onTrackChange,
}: MonitoringViewProps) {
  const { isAuthenticated, hasRole, handleApiError } = useAuth();
  const canMaintain = hasRole("MAINTAINER");
  const hasReadings = sessionReadings.length > 0;

  // Live Telemetry Stream State
  const [liveTelemetry, setLiveTelemetry] = useState<AssetTelemetrySummary | null>(null);
  const [liveLoading, setLiveLoading] = useState<boolean>(false);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [selectedCondition, setSelectedCondition] = useState<string>("STABLE_BASELINE");
  const [simLoading, setSimLoading] = useState<boolean>(false);
  const [simMessage, setSimMessage] = useState<string | null>(null);
  const [simError, setSimError] = useState<string | null>(null);

  const loadLiveTelemetry = useCallback(async () => {
    if (!isAuthenticated) return;
    try {
      setLiveLoading(true);
      setLiveError(null);
      const data = await fetchAssetTelemetry("PUMP-01");
      setLiveTelemetry(data);
    } catch (err: unknown) {
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setLiveTelemetry(null);
        return;
      }
      setLiveError(formatApiError(err, "Unable to fetch live asset telemetry."));
    } finally {
      setLiveLoading(false);
    }
  }, [handleApiError, isAuthenticated]);

  useEffect(() => {
    if (!isAuthenticated) {
      setLiveTelemetry(null);
      setLiveError(null);
      setSimMessage(null);
      setSimError(null);
      return;
    }
    if (activeTrack === "live") {
      void loadLiveTelemetry();
    }
  }, [activeTrack, isAuthenticated, loadLiveTelemetry]);

  const handleTriggerSim = async () => {
    if (!isAuthenticated || !canMaintain || simLoading) return;
    try {
      setSimLoading(true);
      setSimMessage(null);
      setSimError(null);
      await triggerTelemetrySimulation(selectedCondition);
      await loadLiveTelemetry();
      setSimMessage(`Injected condition: ${selectedCondition}`);
    } catch (e: unknown) {
      handleApiError(e);
      if (isUnauthorizedError(e)) {
        setLiveTelemetry(null);
        return;
      }
      setSimError(formatApiError(e, "Telemetry simulation failed."));
    } finally {
      setSimLoading(false);
    }
  };

  // Transform recent AI4I readings for charts
  const chartData = sessionReadings
    .slice(0, 30)
    .reverse()
    .map((item) => {
      const air = item.reading["Air temperature [K]"];
      const proc = item.reading["Process temperature [K]"];
      const speed = item.reading["Rotational speed [rpm]"];
      const torque = item.reading["Torque [Nm]"];
      const wear = item.reading["Tool wear [min]"];
      const powerW = Math.round(torque * (speed * ((2 * Math.PI) / 60)));
      const deltaT = Number((proc - air).toFixed(2));

      return {
        tick: item.metadata.tick,
        airTemp: Number(air.toFixed(1)),
        procTemp: Number(proc.toFixed(1)),
        deltaT,
        speed,
        torque: Number(torque.toFixed(1)),
        powerW,
        wear,
        score: Number(item.prediction.estimated_anomaly_score.toFixed(4)),
      };
    });

  // Reference CWRU vibration benchmark profiles from accepted cwru_features_v1.csv
  const cwruProfiles = [
    {
      condition: "Normal Health (Rec 97)",
      rms: 0.071,
      peakToPeak: 0.488,
      kurtosis: 2.87,
      crestFactor: 3.52,
      bpfo: 76.1,
      bpfi: 13.1,
      twoBsf: 13.1,
      color: "#10b981",
    },
    {
      condition: "Inner Race 0.007\" (Rec 105)",
      rms: 0.287,
      peakToPeak: 2.667,
      kurtosis: 5.47,
      crestFactor: 5.18,
      bpfo: 2736.1,
      bpfi: 138628.1,
      twoBsf: 591.0,
      color: "#f59e0b",
    },
    {
      condition: "Ball Flaw 0.007\" (Rec 118)",
      rms: 0.136,
      peakToPeak: 1.003,
      kurtosis: 3.05,
      crestFactor: 3.75,
      bpfo: 242.7,
      bpfi: 1172.0,
      twoBsf: 1932.9,
      color: "#3b82f6",
    },
    {
      condition: "Outer Race 0.007\" (Rec 130)",
      rms: 0.684,
      peakToPeak: 6.626,
      kurtosis: 7.64,
      crestFactor: 5.20,
      bpfo: 1832415.4,
      bpfi: 396.0,
      twoBsf: 42503.6,
      color: "#8b5cf6",
    },
  ];

  // Raw waveform preview data for Live Telemetry
  const waveformData =
    liveTelemetry?.latest_window?.samples_preview.map((sample, idx) => ({
      sampleIdx: idx,
      accel_g: Number(sample.toFixed(4)),
    })) || [];

  return (
    <div className="space-y-6">
      {/* Header Notice and Track Switcher */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Activity className="w-5 h-5 text-indigo-600" />
            <h2 className="text-base font-bold text-slate-900">Condition Monitoring Telemetry</h2>
          </div>
          <p className="text-xs text-slate-500 mt-1 max-w-3xl leading-relaxed">
            {activeTrack === "live"
              ? "Live edge telemetry ingestion stream from plant machinery and deterministic industrial sensor simulators (Stage 4A)."
              : activeTrack === "ai4i"
              ? "Simulated sensor parameter trends, thermodynamic ΔT profiles, and mechanical power envelopes generated by the AI4I state-machine simulator."
              : "Vibration feature signatures, spectral moments, and envelope powers processed from CWRU bearing benchmark recordings."}
          </p>
        </div>

        <div className="flex items-center bg-slate-100 p-1 rounded-lg border border-slate-200 text-xs">
          <button
            type="button"
            onClick={() => onTrackChange && onTrackChange("live")}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTrack === "live"
                ? "bg-white text-emerald-700 shadow-xs font-semibold"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Live Telemetry
          </button>
          <button
            type="button"
            onClick={() => onTrackChange && onTrackChange("ai4i")}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTrack === "ai4i"
                ? "bg-white text-indigo-700 shadow-xs font-semibold"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            AI4I Telemetry
          </button>
          <button
            type="button"
            onClick={() => onTrackChange && onTrackChange("cwru")}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTrack === "cwru"
                ? "bg-white text-amber-700 shadow-xs font-semibold"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            CWRU Vibration
          </button>
        </div>
      </div>

      {/* =====================================================================
          STAGE 4A: LIVE TELEMETRY STREAM & WAVEFORM PREVIEW
      ===================================================================== */}
      {activeTrack === "live" && (() => {
        const dq = liveTelemetry?.data_quality ?? null;
        const totalEvents = dq && typeof dq.total_quality_events === "number" ? dq.total_quality_events : null;
        const rejectedCount = dq && typeof dq.rejected_batches === "number" ? dq.rejected_batches : 0;
        const dqStatus = dq?.status ?? (totalEvents === null ? "UNAVAILABLE" : rejectedCount > 0 ? "DEGRADED" : totalEvents > 0 ? "WARNING" : "HEALTHY");

        const qualityBadgeClass =
          dqStatus === "HEALTHY"
            ? "bg-emerald-50 text-emerald-700 border-emerald-200"
            : dqStatus === "WARNING"
            ? "bg-amber-50 text-amber-800 border-amber-200"
            : dqStatus === "DEGRADED"
            ? "bg-rose-50 text-rose-700 border-rose-200"
            : "bg-slate-100 text-slate-600 border-slate-200";

        const qualityLabel =
          dqStatus === "UNAVAILABLE"
            ? "Quality: UNAVAILABLE"
            : dqStatus === "HEALTHY"
            ? "Quality: HEALTHY (0 Events)"
            : `Quality: ${dqStatus} (${totalEvents ?? 0} Events)`;

        return (
        <div className="space-y-6">
          {/* Simulator Control & Quality Header */}
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
            {liveError && (
              <div className="p-3 bg-rose-50 border border-rose-200 text-rose-700 rounded-lg text-xs flex items-center gap-2" role="alert">
                <AlertTriangle className="w-4 h-4 flex-shrink-0" />
                <span>{liveError}</span>
              </div>
            )}

            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pb-3 border-b border-slate-100">
              <div>
                <span className="text-[10px] font-mono text-slate-400 uppercase">Monitored Asset</span>
                <h3 className="text-sm font-bold text-slate-900">
                  {liveTelemetry?.asset_name || "Centrifugal Slurry Pump #1"} (PUMP-01)
                </h3>
              </div>

              {/* Data Quality & Status Badges */}
              <div className="flex items-center gap-2">
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Status: {liveTelemetry?.operating_status || "UNKNOWN"}
                </span>
                <span
                  data-testid="telemetry-quality-badge"
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border ${qualityBadgeClass}`}
                >
                  {qualityLabel}
                </span>
              </div>
            </div>

            {dq && (
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-[11px] font-mono bg-slate-50 border border-slate-100 rounded-lg p-2.5" data-testid="telemetry-quality-counters">
                <div>
                  <span className="text-slate-400 block text-[10px]">Received</span>
                  <span className="font-bold text-slate-800">{dq.received_batches}</span>
                </div>
                <div>
                  <span className="text-slate-400 block text-[10px]">Accepted</span>
                  <span className="font-bold text-emerald-700">{dq.accepted_batches}</span>
                </div>
                <div>
                  <span className="text-slate-400 block text-[10px]">Rejected</span>
                  <span className="font-bold text-rose-700">{dq.rejected_batches}</span>
                </div>
                <div>
                  <span className="text-slate-400 block text-[10px]">Duplicates</span>
                  <span className="font-bold text-amber-700">{dq.duplicate_batches}</span>
                </div>
                <div>
                  <span className="text-slate-400 block text-[10px]">Seq Gaps</span>
                  <span className="font-bold text-amber-700">{dq.sequence_gaps}</span>
                </div>
              </div>
            )}

            {/* Ingestion Simulator Controls */}
            <div className="flex flex-wrap items-center gap-3 pt-1">
              <span className="text-xs font-semibold text-slate-700">Simulate Operating Condition:</span>
              <select
                value={selectedCondition}
                onChange={(e) => setSelectedCondition(e.target.value)}
                className="text-xs px-3 py-1.5 border border-slate-300 rounded-lg bg-white text-slate-800 font-medium focus:ring-2 focus:ring-emerald-500 focus:outline-none"
              >
                <option value="STABLE_BASELINE">Nominal Baseline (Steady Operation)</option>
                <option value="INCREASED_AMPLITUDE">Increased Vibration (Unbalance)</option>
                <option value="INCREASED_PERIODIC_VIBRATION">Periodic Impacting (Outer Race Defect)</option>
                <option value="IMPULSIVE_DISTURBANCES">Impulsive Transients (Cavitation / Debris)</option>
                <option value="FREQUENCY_SHIFTED_VIBRATION">Frequency Shift (Speed Variation)</option>
                <option value="INTERMITTENT_SAMPLING_GAPS">Telemetry Packet Loss (Sampling Gaps)</option>
                <option value="SENSOR_DISCONNECTION">Sensor Disconnection (Flatline)</option>
              </select>

              <button
                type="button"
                onClick={handleTriggerSim}
                disabled={liveLoading || simLoading || !canMaintain}
                title={!canMaintain ? "Requires MAINTAINER role or higher" : "Trigger ingestion step"}
                className="px-4 py-1.5 bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold rounded-lg inline-flex items-center gap-1.5 transition shadow-xs disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {liveLoading || simLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                <span>Trigger Ingestion Step</span>
              </button>

              <button
                type="button"
                onClick={() => void loadLiveTelemetry()}
                disabled={liveLoading}
                className="px-3 py-1.5 bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-medium rounded-lg inline-flex items-center gap-1 transition disabled:opacity-50"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${liveLoading ? "animate-spin" : ""}`} />
                <span>Refresh</span>
              </button>

              {simMessage && (
                <span className="text-xs text-emerald-600 font-medium ml-2">{simMessage}</span>
              )}
              {simError && (
                <span className="text-xs text-rose-600 font-medium ml-2" role="alert">{simError}</span>
              )}
            </div>
            {!canMaintain && (
              <p className="text-[11px] text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5" data-testid="telemetry-sim-role-notice">
                Telemetry simulation triggers require MAINTAINER role or higher. Read-only live telemetry monitoring remains active.
              </p>
            )}
          </div>

          {/* Operational Metrics Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[10px] font-mono text-slate-400 uppercase">Vibration RMS</span>
              <p className="text-lg font-bold text-slate-900 mt-1">
                {liveTelemetry?.latest_feature?.rms_g != null ? `${liveTelemetry.latest_feature.rms_g.toFixed(3)} g` : "--"}
              </p>
              <span className="text-[11px] text-slate-500">ISO Limit: 0.15 g</span>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[10px] font-mono text-slate-400 uppercase">Peak-to-Peak</span>
              <p className="text-lg font-bold text-slate-900 mt-1">
                {liveTelemetry?.latest_feature?.peak_to_peak_g != null ? `${liveTelemetry.latest_feature.peak_to_peak_g.toFixed(3)} g` : "--"}
              </p>
              <span className="text-[11px] text-slate-500">Excursion Window</span>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[10px] font-mono text-slate-400 uppercase">Pearson Kurtosis</span>
              <p className="text-lg font-bold text-slate-900 mt-1">
                {liveTelemetry?.latest_feature?.pearson_kurtosis != null ? liveTelemetry.latest_feature.pearson_kurtosis.toFixed(2) : "--"}
              </p>
              <span className="text-[11px] text-slate-500">Baseline = 3.0</span>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[10px] font-mono text-slate-400 uppercase">Dominant Frequency</span>
              <p className="text-lg font-bold text-slate-900 mt-1">
                {liveTelemetry?.latest_feature?.dominant_frequency_hz != null ? `${liveTelemetry.latest_feature.dominant_frequency_hz.toFixed(1)} Hz` : "--"}
              </p>
              <span className="text-[11px] text-slate-500">1X Shaft = 29.5 Hz</span>
            </div>
          </div>

          {/* Real-Time Waveform Preview Chart */}
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <div className="flex items-center justify-between pb-2 border-b border-slate-100">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Accelerometer Waveform (Sliding Window Preview)</h3>
                <p className="text-xs text-slate-400">Drive-end accelerometer channel (ACCEL-PUMP-01-DE) sampled at 2,048 Hz</p>
              </div>
              <span className="text-[10px] font-mono text-slate-400">
                {liveTelemetry?.latest_window?.sample_count || 0} samples in window
              </span>
            </div>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={waveformData}>
                  <XAxis dataKey="sampleIdx" tick={{ fontSize: 10 }} label={{ value: "Sample Index", position: "insideBottom", offset: -5, fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} label={{ value: "Acceleration [g]", angle: -90, position: "insideLeft", fontSize: 10 }} />
                  <Tooltip />
                  <Line type="monotone" dataKey="accel_g" stroke="#10b981" dot={false} strokeWidth={1.5} name="Acceleration [g]" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
        );
      })()}

      {/* =====================================================================
          AI4I TELEMETRY MONITORING
      ===================================================================== */}
      {activeTrack === "ai4i" && (
        <>
          {hasReadings ? (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Temperature & Delta T Trend */}
              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <div className="flex items-center justify-between pb-2 border-b border-slate-100">
                  <h3 className="text-sm font-semibold text-slate-900">Thermodynamic Profiles (ΔT)</h3>
                  <span className="text-[10px] font-mono text-slate-400">Target &Delta;T &gt; 8.6K</span>
                </div>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>
                      <XAxis dataKey="tick" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Line type="monotone" dataKey="airTemp" stroke="#94a3b8" name="Air Temp [K]" dot={false} />
                      <Line type="monotone" dataKey="procTemp" stroke="#f59e0b" name="Process Temp [K]" dot={false} />
                      <Line type="monotone" dataKey="deltaT" stroke="#6366f1" name="ΔT [K]" strokeWidth={2} dot={false} />
                      <ReferenceLine y={8.6} stroke="#ef4444" strokeDasharray="3 3" label={{ value: "HDF Cutoff (8.6K)", fill: "#ef4444", fontSize: 10 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Speed & Torque Power Envelope */}
              <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
                <div className="flex items-center justify-between pb-2 border-b border-slate-100">
                  <h3 className="text-sm font-semibold text-slate-900">Mechanical Power Envelope</h3>
                  <span className="text-[10px] font-mono text-slate-400">Nominal 3.5k - 9kW</span>
                </div>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>
                      <XAxis dataKey="tick" tick={{ fontSize: 10 }} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Line type="monotone" dataKey="powerW" stroke="#8b5cf6" name="Power [W]" strokeWidth={2} dot={false} />
                      <ReferenceLine y={9000} stroke="#ef4444" strokeDasharray="3 3" label={{ value: "PWF Max (9kW)", fill: "#ef4444", fontSize: 10 }} />
                      <ReferenceLine y={3500} stroke="#f59e0b" strokeDasharray="3 3" label={{ value: "PWF Min (3.5kW)", fill: "#f59e0b", fontSize: 10 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          ) : (
            <div className="bg-white p-12 rounded-xl border border-slate-200 shadow-sm text-center text-slate-500 space-y-3">
              <Activity className="w-10 h-10 text-slate-300 mx-auto" />
              <p className="text-sm font-medium text-slate-700">No Streaming AI4I Telemetry Active</p>
              <p className="text-xs max-w-sm mx-auto">
                Launch the stochastic Development Simulator to step through operational milling cycles and visualize live parameter trends.
              </p>
              {onNavigateToSimulator && (
                <button
                  type="button"
                  onClick={onNavigateToSimulator}
                  className="px-4 py-2 bg-indigo-600 hover:bg-indigo-700 text-white rounded-lg text-xs font-semibold inline-flex items-center gap-2 transition"
                >
                  <span>Launch Simulator</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          )}
        </>
      )}

      {/* =====================================================================
          CWRU VIBRATION MONITORING PROFILES
      ===================================================================== */}
      {activeTrack === "cwru" && (
        <div className="space-y-6">
          <div className="p-3.5 bg-blue-50 border border-blue-200 rounded-xl text-xs text-blue-900 flex items-start gap-2.5">
            <Info className="w-4 h-4 text-blue-600 flex-shrink-0 mt-0.5" />
            <p className="leading-relaxed">
              <strong>Benchmark Vibration Signatures:</strong> Profiles below illustrate representative 16-feature distributions extracted from CWRU drive-end accelerometers (12 kHz) under 1797 RPM (0 HP) nominal and EDM fault conditions. This is benchmark laboratory feature data, not an active IoT sensor stream.
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Acceleration RMS and Peak-to-Peak Comparison */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <div className="flex items-center justify-between pb-2 border-b border-slate-100">
                <h3 className="text-sm font-semibold text-slate-900">Vibration Amplitude Severity [g]</h3>
                <span className="text-[10px] font-mono text-slate-400">RMS vs Peak-to-Peak</span>
              </div>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={cwruProfiles}>
                    <XAxis dataKey="condition" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Bar dataKey="rms" fill="#6366f1" name="RMS [g]" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="peakToPeak" fill="#f59e0b" name="Peak-to-Peak [g]" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Envelope Power Comparison (BPFO vs BPFI vs 2BSF) */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <div className="flex items-center justify-between pb-2 border-b border-slate-100">
                <h3 className="text-sm font-semibold text-slate-900">Characteristic Defect Envelope Powers</h3>
                <span className="text-[10px] font-mono text-slate-400">BPFO vs BPFI vs 2BSF</span>
              </div>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={cwruProfiles}>
                    <XAxis dataKey="condition" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Bar dataKey="bpfo" fill="#8b5cf6" name="BPFO Envelope Power" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="bpfi" fill="#f59e0b" name="BPFI Envelope Power" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="twoBsf" fill="#3b82f6" name="2BSF Envelope Power" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
