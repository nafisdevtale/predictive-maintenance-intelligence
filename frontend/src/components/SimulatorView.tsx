"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import {
  initializeSimulator,
  stepSimulator,
  SimulatorStepResult,
  SensorReading,
  formatApiError,
  isUnauthorizedError,
} from "@/lib/api";
import {
  Play,
  Pause,
  RotateCcw,
  SkipForward,
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Thermometer,
  Gauge,
  Zap,
  Wrench,
  Cpu,
  Radio,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ReferenceLine,
} from "recharts";

interface SimulatorViewProps {
  onSessionReadingAdded: (reading: SimulatorStepResult) => void;
  decisionThreshold: number;
}

export function SimulatorView({ onSessionReadingAdded, decisionThreshold }: SimulatorViewProps) {
  const { isAuthenticated, hasRole, handleApiError } = useAuth();
  const canOperate = hasRole("OPERATOR");
  const [scenario, setScenario] = useState<string>("normal");
  const [machineType, setMachineType] = useState<string>("L");
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [stepIntervalMs, setStepIntervalMs] = useState<number>(1500);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Simulator state stored in client memory (Vercel serverless friendly)
  const [simState, setSimState] = useState<any>(null);
  const [latestStep, setLatestStep] = useState<SimulatorStepResult | null>(null);
  const [telemetryHistory, setTelemetryHistory] = useState<any[]>([]);

  const isRunningRef = useRef(isRunning);
  isRunningRef.current = isRunning;
  const simStateRef = useRef(simState);
  simStateRef.current = simState;
  const isSteppingRef = useRef(false);
  const initSeqRef = useRef(0);

  // Initialize simulator (OPERATOR+ only)
  const handleInitialize = useCallback(
    async (selectedScenario = scenario, selectedType = machineType) => {
      if (!isAuthenticated || !canOperate) {
        return;
      }
      const seq = ++initSeqRef.current;
      setLoading(true);
      setError(null);
      try {
        const res = await initializeSimulator(selectedScenario, selectedType, Date.now() % 10000);
        if (seq !== initSeqRef.current) return;
        setSimState(res.state);
        setLatestStep(null);
        setTelemetryHistory([]);
      } catch (err: unknown) {
        if (seq !== initSeqRef.current) return;
        handleApiError(err);
        if (isUnauthorizedError(err)) {
          setSimState(null);
          setLatestStep(null);
          setTelemetryHistory([]);
          setIsRunning(false);
          return;
        }
        setError(formatApiError(err, "Failed to initialize simulator"));
      } finally {
        if (seq === initSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [canOperate, handleApiError, isAuthenticated, machineType, scenario]
  );

  useEffect(() => {
    if (!isAuthenticated) {
      setIsRunning(false);
      setSimState(null);
      setLatestStep(null);
      setTelemetryHistory([]);
      setError(null);
      return;
    }
    if (!canOperate) {
      setIsRunning(false);
      setSimState(null);
      setError(null);
      return;
    }
    void handleInitialize();
    // Only re-trigger when authentication/role eligibility changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isAuthenticated, canOperate]);

  // Step function with concurrency and RBAC guard
  const handleStep = useCallback(async () => {
    if (!isAuthenticated || !canOperate || isSteppingRef.current || !simStateRef.current) return;
    isSteppingRef.current = true;
    setError(null);
    try {
      const result = await stepSimulator(simStateRef.current);
      setSimState(result.next_state);
      setLatestStep(result);
      onSessionReadingAdded(result);

      // Add to Recharts history buffer (max 30 ticks)
      const dataPoint = {
        tick: result.metadata.tick,
        score: result.prediction.estimated_anomaly_score,
        air_temp: result.reading["Air temperature [K]"],
        proc_temp: result.reading["Process temperature [K]"],
        speed: result.reading["Rotational speed [rpm]"],
        torque: result.reading["Torque [Nm]"],
        tool_wear: result.reading["Tool wear [min]"],
      };

      setTelemetryHistory((prev) => {
        const next = [...prev, dataPoint];
        return next.length > 30 ? next.slice(next.length - 30) : next;
      });
    } catch (err: unknown) {
      setIsRunning(false);
      handleApiError(err);
      if (isUnauthorizedError(err)) {
        setSimState(null);
        setLatestStep(null);
        setTelemetryHistory([]);
        return;
      }
      setError(formatApiError(err, "Error advancing simulation step"));
    } finally {
      isSteppingRef.current = false;
    }
  }, [canOperate, handleApiError, isAuthenticated, onSessionReadingAdded]);

  // Interval loop
  useEffect(() => {
    if (!isRunning || !isAuthenticated || !canOperate) return;

    const timer = setInterval(() => {
      void handleStep();
    }, stepIntervalMs);

    return () => clearInterval(timer);
  }, [canOperate, handleStep, isAuthenticated, isRunning, stepIntervalMs]);

  const handleScenarioChange = (newScenario: string) => {
    setScenario(newScenario);
    setIsRunning(false);
    if (canOperate) {
      void handleInitialize(newScenario, machineType);
    }
  };

  const handleTypeChange = (newType: string) => {
    setMachineType(newType);
    setIsRunning(false);
    if (canOperate) {
      void handleInitialize(scenario, newType);
    }
  };

  const currentScore = latestStep?.prediction.estimated_anomaly_score ?? 0.0;
  const currentStatus = latestStep?.prediction.status ?? "NORMAL_OPERATION";
  const currentReading = latestStep?.reading;

  return (
    <div className="space-y-6">
      {/* Top Banner Notice */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Radio className="w-5 h-5 text-indigo-600 animate-pulse" />
            <h2 className="text-base font-bold text-slate-900">Development Telemetry Simulator</h2>
          </div>
          <p className="text-xs text-slate-500 mt-1 max-w-3xl leading-relaxed">
            Stateless synthetic testbed generating physics-grounded random-walk sensor telemetry within empirical UCI AI4I 2020 domain boundaries. Use to validate model responsiveness across standard and anomalous operational profiles.
          </p>
        </div>
        <span className="text-[10px] font-mono uppercase bg-indigo-50 text-indigo-700 px-2.5 py-1 rounded border border-indigo-200 whitespace-nowrap hidden sm:inline-block font-semibold">
          Synthetic Testbed
        </span>
      </div>

      {!canOperate && (
        <div
          className="p-3 bg-amber-50 border border-amber-200 text-amber-800 rounded-lg text-xs flex items-center gap-2"
          data-testid="simulator-role-notice"
        >
          <AlertTriangle className="w-4 h-4 flex-shrink-0 text-amber-600" />
          <span>
            Read-only access: Simulator initialization and stepping require OPERATOR role or higher.
          </span>
        </div>
      )}

      {error && (
        <div className="p-3 bg-rose-50 border border-rose-200 text-rose-700 rounded-lg text-xs" role="alert">
          {error}
        </div>
      )}

      {/* Control Panel */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 items-end">
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Operational Scenario
            </label>
            <select
              value={scenario}
              onChange={(e) => handleScenarioChange(e.target.value)}
              className="w-full text-xs border border-slate-300 rounded-lg px-3 py-2 bg-slate-50 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            >
              <option value="normal">Normal Operation (Baseline)</option>
              <option value="elevated_load">Elevated Load (High Torque / Low Speed)</option>
              <option value="thermal_stress">Thermal Stress (Poor Heat Dissipation)</option>
              <option value="high_tool_wear">High Tool Wear (End of Life Cycle)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Machine Quality Variant
            </label>
            <select
              value={machineType}
              onChange={(e) => handleTypeChange(e.target.value)}
              className="w-full text-xs border border-slate-300 rounded-lg px-3 py-2 bg-slate-50 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            >
              <option value="L">Type L (Standard Quality - 60% of fleet)</option>
              <option value="M">Type M (Medium Quality - 30% of fleet)</option>
              <option value="H">Type H (High Quality - 10% of fleet)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Stream Interval
            </label>
            <select
              value={stepIntervalMs}
              onChange={(e) => setStepIntervalMs(Number(e.target.value))}
              className="w-full text-xs border border-slate-300 rounded-lg px-3 py-2 bg-slate-50 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            >
              <option value={1000}>Fast (1.0 s / tick)</option>
              <option value={1500}>Normal (1.5 s / tick)</option>
              <option value={2500}>Slow (2.5 s / tick)</option>
            </select>
          </div>

          <div className="flex items-center gap-2">
            {!isRunning ? (
              <button
                onClick={() => setIsRunning(true)}
                disabled={loading || !simState || !canOperate}
                title={!canOperate ? "Requires OPERATOR role or higher" : "Start simulation"}
                className="flex-1 flex items-center justify-center gap-1.5 bg-emerald-600 hover:bg-emerald-700 text-white font-medium py-2 px-3 rounded-lg text-xs shadow-sm transition disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <Play className="w-3.5 h-3.5" /> Start
              </button>
            ) : (
              <button
                onClick={() => setIsRunning(false)}
                className="flex-1 flex items-center justify-center gap-1.5 bg-amber-600 hover:bg-amber-700 text-white font-medium py-2 px-3 rounded-lg text-xs shadow-sm transition"
              >
                <Pause className="w-3.5 h-3.5" /> Pause
              </button>
            )}

            <button
              type="button"
              onClick={() => void handleStep()}
              disabled={isRunning || loading || !simState || !canOperate}
              aria-label="Step Single Tick"
              className="p-2 border border-slate-300 bg-slate-50 hover:bg-slate-100 text-slate-700 rounded-lg transition disabled:opacity-50 disabled:cursor-not-allowed"
              title={!canOperate ? "Requires OPERATOR role or higher" : "Step Single Tick"}
            >
              <SkipForward className="w-4 h-4" />
            </button>

            <button
              type="button"
              onClick={() => {
                setIsRunning(false);
                void handleInitialize();
              }}
              disabled={loading || !canOperate}
              aria-label="Reset Simulator"
              className="p-2 border border-slate-300 bg-slate-50 hover:bg-slate-100 text-slate-700 rounded-lg transition disabled:opacity-50 disabled:cursor-not-allowed"
              title={!canOperate ? "Requires OPERATOR role or higher" : "Reset Simulator"}
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>

      {/* Live Status & Gauge Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Anomaly Gauge Card */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
                Predicted Anomaly Risk
              </span>
              <span
                className={`text-[10px] font-bold px-2.5 py-0.5 rounded-full ${
                  currentStatus === "MAINTENANCE_REQUIRED"
                    ? "bg-rose-100 text-rose-800 border border-rose-200"
                    : currentStatus === "ATTENTION_ADVISED"
                    ? "bg-amber-100 text-amber-800 border border-amber-200"
                    : "bg-emerald-100 text-emerald-800 border border-emerald-200"
                }`}
              >
                {currentStatus.replace("_", " ")}
              </span>
            </div>

            <div className="mt-4 flex items-baseline justify-between">
              <div>
                <span className="text-3xl font-extrabold text-slate-900 font-mono">
                  {currentScore.toFixed(4)}
                </span>
                <span className="text-xs text-slate-500 ml-1.5">[0.0 - 1.0]</span>
              </div>
              <div className="text-right text-xs">
                <span className="text-slate-500">Cutoff: </span>
                <span className="font-mono font-bold text-amber-700">{decisionThreshold.toFixed(2)}</span>
              </div>
            </div>

            {/* Score Bar with Threshold */}
            <div className="mt-4 relative pt-1">
              <div className="overflow-hidden h-2.5 text-xs flex rounded-full bg-slate-100 border border-slate-200">
                <div
                  style={{ width: `${Math.min(currentScore * 100, 100)}%` }}
                  className={`shadow-none flex flex-col text-center whitespace-nowrap text-white justify-center transition-all duration-300 ${
                    currentScore >= decisionThreshold ? "bg-rose-500" : "bg-emerald-500"
                  }`}
                />
              </div>
              <div
                className="absolute top-0 w-0.5 h-4 bg-slate-900"
                style={{ left: `${decisionThreshold * 100}%` }}
                title={`Decision Cutoff: ${decisionThreshold}`}
              />
              <div className="flex justify-between text-[10px] text-slate-500 mt-1 font-mono">
                <span>0.00 (Normal)</span>
                <span className="font-semibold text-slate-700">Cutoff: {decisionThreshold.toFixed(2)}</span>
                <span>1.00 (Failure)</span>
              </div>
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-100 text-[11px] text-slate-500">
            {latestStep?.prediction.score_interpretation ||
              "Run the simulator to stream live synthetic telemetry into the model."}
          </div>
        </div>

        {/* Current Live Sensor Readings */}
        <div className="lg:col-span-2 bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between pb-3 border-b border-slate-100">
            <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
              Instantaneous Telemetry Channel Values (Tick #{latestStep?.metadata.tick ?? 0})
            </span>
            {latestStep?.metadata.tool_replaced && (
              <span className="text-[10px] bg-indigo-100 text-indigo-700 font-semibold px-2 py-0.5 rounded">
                Tool Replaced (Cycle #{latestStep.metadata.tool_cycle})
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mt-3">
            <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
              <div className="flex items-center gap-1.5 text-slate-500 text-xs font-medium">
                <Thermometer className="w-3.5 h-3.5 text-blue-500" /> Air Temp
              </div>
              <div className="text-base font-bold text-slate-900 font-mono mt-1">
                {currentReading ? `${currentReading["Air temperature [K]"].toFixed(1)} K` : "--"}
              </div>
              <span className="text-[10px] text-slate-400">295.3 - 304.5 K</span>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
              <div className="flex items-center gap-1.5 text-slate-500 text-xs font-medium">
                <Thermometer className="w-3.5 h-3.5 text-rose-500" /> Process Temp
              </div>
              <div className="text-base font-bold text-slate-900 font-mono mt-1">
                {currentReading ? `${currentReading["Process temperature [K]"].toFixed(1)} K` : "--"}
              </div>
              <span className="text-[10px] text-slate-400">305.7 - 313.8 K</span>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
              <div className="flex items-center gap-1.5 text-slate-500 text-xs font-medium">
                <Gauge className="w-3.5 h-3.5 text-emerald-500" /> Spindle Speed
              </div>
              <div className="text-base font-bold text-slate-900 font-mono mt-1">
                {currentReading ? `${currentReading["Rotational speed [rpm]"]} rpm` : "--"}
              </div>
              <span className="text-[10px] text-slate-400">1168 - 2886 rpm</span>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
              <div className="flex items-center gap-1.5 text-slate-500 text-xs font-medium">
                <Zap className="w-3.5 h-3.5 text-amber-500" /> Torque
              </div>
              <div className="text-base font-bold text-slate-900 font-mono mt-1">
                {currentReading ? `${currentReading["Torque [Nm]"].toFixed(1)} Nm` : "--"}
              </div>
              <span className="text-[10px] text-slate-400">3.8 - 76.6 Nm</span>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
              <div className="flex items-center gap-1.5 text-slate-500 text-xs font-medium">
                <Wrench className="w-3.5 h-3.5 text-purple-500" /> Tool Wear
              </div>
              <div className="text-base font-bold text-slate-900 font-mono mt-1">
                {currentReading ? `${currentReading["Tool wear [min]"]} min` : "--"}
              </div>
              <span className="text-[10px] text-slate-400">Cycle #{latestStep?.metadata.tool_cycle ?? 1}</span>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
              <div className="flex items-center gap-1.5 text-slate-500 text-xs font-medium">
                <Zap className="w-3.5 h-3.5 text-indigo-500" /> Spindle Power
              </div>
              <div className="text-base font-bold text-slate-900 font-mono mt-1">
                {currentReading
                  ? `${Math.round(
                      (currentReading["Torque [Nm]"] *
                        currentReading["Rotational speed [rpm]"] *
                        2 *
                        Math.PI) /
                        60
                    )} W`
                  : "--"}
              </div>
              <span className="text-[10px] text-slate-400">P = &tau; &times; &omega;</span>
            </div>
          </div>
        </div>
      </div>

      {/* Real-time Recharts Graphs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Chart 1: Anomaly Score Over Time */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between pb-3 border-b border-slate-100 mb-2">
            <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider">
              Model Estimated Anomaly Score Trend
            </h4>
            <span className="text-[10px] font-mono text-slate-400">Last 30 Ticks</span>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={telemetryHistory}>
                <XAxis dataKey="tick" stroke="#94a3b8" fontSize={10} />
                <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={10} />
                <Tooltip />
                <ReferenceLine
                  y={decisionThreshold}
                  stroke="#ef4444"
                  strokeDasharray="3 3"
                  label={{ value: `Cutoff (${decisionThreshold})`, fill: "#ef4444", fontSize: 10 }}
                />
                <Line
                  type="monotone"
                  dataKey="score"
                  stroke="#6366f1"
                  strokeWidth={2}
                  dot={{ r: 2 }}
                  isAnimationActive={false}
                  name="Anomaly Score"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 2: Mechanical Coupling (Torque & Speed) */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between pb-3 border-b border-slate-100 mb-2">
            <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider">
              Mechanical Coupling (Torque vs Rotational Speed)
            </h4>
            <span className="text-[10px] font-mono text-slate-400">Full 3000 RPM Range</span>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={telemetryHistory}>
                <XAxis dataKey="tick" stroke="#94a3b8" fontSize={10} />
                <YAxis yAxisId="left" stroke="#3b82f6" fontSize={10} domain={[1000, 3000]} />
                <YAxis yAxisId="right" orientation="right" stroke="#f59e0b" fontSize={10} domain={[0, 80]} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 10 }} />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="speed"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                  name="Speed [rpm]"
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="torque"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                  name="Torque [Nm]"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
