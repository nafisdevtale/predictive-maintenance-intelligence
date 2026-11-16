import React from "react";
import { AlertCircle, ShieldAlert, RefreshCw } from "lucide-react";

export function CompactSafetyDisclosure() {
  return (
    <div className="bg-slate-100 border border-slate-200 px-3.5 py-1.5 rounded-lg flex items-center justify-between text-xs text-slate-600 gap-3">
      <div className="flex items-center gap-2">
        <ShieldAlert className="w-3.5 h-3.5 text-slate-500 flex-shrink-0" />
        <span>
          <strong className="font-semibold text-slate-700">Safety Notice:</strong> Anomaly scores and risk indicators are benchmark-derived decision-support estimates. All maintenance decisions must be verified by certified personnel.
        </span>
      </div>
      <span className="text-[10px] uppercase font-mono tracking-wider text-slate-500 bg-slate-200/80 px-2 py-0.5 rounded whitespace-nowrap hidden sm:inline-block">
        ISO / AI4I Benchmark
      </span>
    </div>
  );
}

export function ApiDisconnectedAlert({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="bg-rose-50 border border-rose-200 p-3 rounded-lg text-xs text-rose-800 flex items-center justify-between gap-4">
      <div className="flex items-center gap-2">
        <AlertCircle className="w-4 h-4 text-rose-600 flex-shrink-0" />
        <span>
          <strong className="font-semibold">Backend Offline:</strong> Unable to connect to the predictive intelligence service. Sensor inference and live simulator endpoints are currently unreachable.
        </span>
      </div>
      <button
        onClick={onRetry}
        className="flex items-center gap-1.5 px-3 py-1 bg-rose-600 hover:bg-rose-700 text-white rounded font-medium text-xs transition flex-shrink-0"
      >
        <RefreshCw className="w-3 h-3" /> Reconnect
      </button>
    </div>
  );
}
