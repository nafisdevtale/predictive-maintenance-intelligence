"use client";

import React, { useCallback, useEffect, useState } from "react";
import { useAuth } from "@/context/AuthContext";
import {
  SimulatorStepResult,
  OverviewResponse,
  V2ConfigResponse,
  V2DatasetRecord,
  V2ModelRecord,
  V2SchemaRecord,
  V2AuditRecord,
  fetchV2Datasets,
  fetchV2Models,
  fetchV2Schemas,
  fetchV2AuditTrail,
  formatApiError,
  isUnauthorizedError,
} from "@/lib/api";
import {
  Download,
  FileSpreadsheet,
  AlertCircle,
  Database,
  ExternalLink,
  ShieldCheck,
  BookOpen,
  Search,
  CheckCircle2,
  Cpu,
  Layers,
  Clock,
  RefreshCw,
} from "lucide-react";

interface DataAuditViewProps {
  sessionReadings: SimulatorStepResult[];
  overview: OverviewResponse | null;
  activeTrack?: "ai4i" | "cwru" | "live" | "operational";
  onTrackChange?: (track: "ai4i" | "cwru" | "live" | "operational") => void;
  v2Config?: V2ConfigResponse | null;
}

export function DataAuditView({
  sessionReadings,
  overview,
  activeTrack = "ai4i",
  onTrackChange,
  v2Config,
}: DataAuditViewProps) {
  const [filterQuery, setFilterQuery] = useState<string>("");
  const [activeTab, setActiveTab] = useState<"datasets" | "models" | "schemas" | "audit_log">("datasets");

  const [datasets, setDatasets] = useState<V2DatasetRecord[]>([]);
  const [models, setModels] = useState<V2ModelRecord[]>([]);
  const [schemas, setSchemas] = useState<V2SchemaRecord[]>([]);
  const [auditRecords, setAuditRecords] = useState<V2AuditRecord[]>([]);
  const { isAuthenticated, hasRole, handleApiError } = useAuth();
  const canViewAuditTrail = hasRole("ADMIN");
  const [loadingRegistries, setLoadingRegistries] = useState<boolean>(false);
  const [registryError, setRegistryError] = useState<string | null>(null);

  const loadRegistryData = useCallback(async () => {
    if (!isAuthenticated) return;
    setLoadingRegistries(true);
    setRegistryError(null);
    try {
      const results = await Promise.allSettled([
        fetchV2Datasets(),
        fetchV2Models(),
        fetchV2Schemas(),
        canViewAuditTrail
          ? fetchV2AuditTrail()
          : Promise.resolve({ audit_records: [] as V2AuditRecord[] }),
      ]);

      const unauthorized = results.find(
        (r): r is PromiseRejectedResult => r.status === "rejected" && isUnauthorizedError(r.reason)
      );
      if (unauthorized) {
        handleApiError(unauthorized.reason);
        setDatasets([]);
        setModels([]);
        setSchemas([]);
        setAuditRecords([]);
        return;
      }

      if (results[0].status === "fulfilled") setDatasets(results[0].value.datasets);
      if (results[1].status === "fulfilled") setModels(results[1].value.models);
      if (results[2].status === "fulfilled") setSchemas(results[2].value.schemas);
      if (results[3].status === "fulfilled") setAuditRecords(results[3].value.audit_records);

      const failures = results.filter(
        (r): r is PromiseRejectedResult => r.status === "rejected"
      );
      if (failures.length > 0) {
        setRegistryError(
          formatApiError(failures[0].reason, "Unable to load one or more registry endpoints.")
        );
      }
    } finally {
      setLoadingRegistries(false);
    }
  }, [canViewAuditTrail, handleApiError, isAuthenticated]);

  useEffect(() => {
    if (!isAuthenticated) {
      setDatasets([]);
      setModels([]);
      setSchemas([]);
      setAuditRecords([]);
      setRegistryError(null);
      return;
    }
    void loadRegistryData();
  }, [isAuthenticated, loadRegistryData]);

  const handleExportCSV = () => {
    if (sessionReadings.length === 0) return;

    const headers = [
      "Tick",
      "Scenario",
      "Machine_Type",
      "Air_temperature_K",
      "Process_temperature_K",
      "Rotational_speed_rpm",
      "Torque_Nm",
      "Tool_wear_min",
      "Tool_Cycle",
      "Tool_Replaced",
      "Estimated_Anomaly_Score",
      "Predicted_Label",
      "Status",
      "Risk_Level",
      "Is_Simulated",
    ];

    const sanitizeCell = (val: any): string => {
      if (val === null || val === undefined) return '""';
      let str = String(val);
      if (/^[=+\-@\t\r]/.test(str)) {
        str = `'${str}`;
      }
      if (str.includes('"') || str.includes(",") || str.includes("\n") || str.includes("\r")) {
        return `"${str.replace(/"/g, '""')}"`;
      }
      return str;
    };

    const rows = sessionReadings.map((item) => [
      item.metadata.tick,
      item.metadata.scenario,
      item.reading.Type,
      item.reading["Air temperature [K]"],
      item.reading["Process temperature [K]"],
      item.reading["Rotational speed [rpm]"],
      item.reading["Torque [Nm]"],
      item.reading["Tool wear [min]"],
      item.metadata.tool_cycle,
      item.metadata.tool_replaced ? "TRUE" : "FALSE",
      item.prediction.estimated_anomaly_score,
      item.prediction.predicted_label,
      item.prediction.status,
      item.prediction.risk_level,
      "TRUE",
    ]);

    const csvContent = [
      headers.map(sanitizeCell).join(","),
      ...rows.map((row) => row.map(sanitizeCell).join(",")),
    ].join("\r\n");

    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.setAttribute("href", url);
    link.setAttribute("download", `predictive_maintenance_audit_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Top Header */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Database className="w-5 h-5 text-indigo-600" />
            <h2 className="text-base font-bold text-slate-900">Multi-Dataset Registry &amp; Audit Trail</h2>
          </div>
          <p className="text-xs text-slate-500 mt-1 max-w-3xl leading-relaxed">
            Inspection catalog for registered industrial datasets, versioned feature schemas, certified model artifacts, and request audit records.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadRegistryData()}
          disabled={loadingRegistries}
          className="px-3 py-1.5 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-lg text-xs font-medium flex items-center gap-1.5 transition border border-slate-200 disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loadingRegistries ? "animate-spin" : ""}`} />
          <span>Refresh Registries</span>
        </button>
      </div>

      {registryError && (
        <div className="p-3 bg-rose-50 border border-rose-200 text-rose-700 rounded-lg text-xs flex items-center gap-2" role="alert">
          <AlertCircle className="w-4 h-4 flex-shrink-0" />
          <span>{registryError}</span>
        </div>
      )}

      {/* Registry Navigation Tabs */}
      <div className="flex items-center gap-2 border-b border-slate-200 pb-3">
        <button
          onClick={() => setActiveTab("datasets")}
          className={`px-3 py-1.5 rounded-lg text-xs font-medium transition flex items-center gap-1.5 ${
            activeTab === "datasets"
              ? "bg-indigo-600 text-white font-semibold shadow-xs"
              : "bg-white text-slate-600 hover:bg-slate-100 border border-slate-200"
          }`}
        >
          <Database className="w-3.5 h-3.5" />
          <span>Datasets ({datasets.length})</span>
        </button>
        <button
          onClick={() => setActiveTab("schemas")}
          className={`px-3 py-1.5 rounded-lg text-xs font-medium transition flex items-center gap-1.5 ${
            activeTab === "schemas"
              ? "bg-indigo-600 text-white font-semibold shadow-xs"
              : "bg-white text-slate-600 hover:bg-slate-100 border border-slate-200"
          }`}
        >
          <Layers className="w-3.5 h-3.5" />
          <span>Feature Schemas ({schemas.length})</span>
        </button>
        <button
          onClick={() => setActiveTab("models")}
          className={`px-3 py-1.5 rounded-lg text-xs font-medium transition flex items-center gap-1.5 ${
            activeTab === "models"
              ? "bg-indigo-600 text-white font-semibold shadow-xs"
              : "bg-white text-slate-600 hover:bg-slate-100 border border-slate-200"
          }`}
        >
          <Cpu className="w-3.5 h-3.5" />
          <span>Model Registry ({models.length})</span>
        </button>
        <button
          onClick={() => setActiveTab("audit_log")}
          className={`px-3 py-1.5 rounded-lg text-xs font-medium transition flex items-center gap-1.5 ${
            activeTab === "audit_log"
              ? "bg-indigo-600 text-white font-semibold shadow-xs"
              : "bg-white text-slate-600 hover:bg-slate-100 border border-slate-200"
          }`}
        >
          <Clock className="w-3.5 h-3.5" />
          <span>Prediction Audit Records ({auditRecords.length + sessionReadings.length})</span>
        </button>
      </div>

      {/* =====================================================================
          DATASETS REGISTRY VIEW
      ===================================================================== */}
      {activeTab === "datasets" && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {datasets.map((d) => (
              <div
                key={d.dataset_id}
                className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3"
              >
                <div className="flex items-center justify-between pb-2 border-b border-slate-100">
                  <div>
                    <span className="text-[10px] font-mono text-slate-400 block">{d.dataset_id}</span>
                    <h3 className="text-sm font-bold text-slate-900">{d.dataset_name}</h3>
                  </div>
                  <span
                    className={`text-[10px] font-mono px-2 py-0.5 rounded border font-semibold ${
                      d.availability_status === "LOCAL_AVAILABLE"
                        ? "bg-emerald-100 text-emerald-800 border-emerald-200"
                        : "bg-slate-100 text-slate-600 border-slate-200"
                    }`}
                  >
                    {d.availability_status}
                  </span>
                </div>

                <p className="text-xs text-slate-600 leading-relaxed">{d.description}</p>

                <div className="space-y-1.5 text-xs border-t border-slate-100 pt-2.5">
                  <div className="flex justify-between">
                    <span className="text-slate-500">Source:</span>
                    <span className="text-slate-800 font-medium text-right max-w-[260px] truncate" title={d.source}>
                      {d.source}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Licence:</span>
                    <span className="text-slate-800 font-mono text-[11px]">{d.licence}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Commercial Usage:</span>
                    <span className="text-slate-700 font-medium">{d.commercial_usage_status}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Data Format:</span>
                    <span className="text-slate-700 font-mono text-[11px]">{d.data_format}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Supported Tasks:</span>
                    <span className="text-indigo-600 font-mono text-[10px]">{d.supported_task_ids.join(", ")}</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* =====================================================================
          FEATURE SCHEMAS REGISTRY VIEW
      ===================================================================== */}
      {activeTab === "schemas" && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {schemas.map((s) => (
              <div
                key={s.feature_schema_id}
                className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3"
              >
                <div className="flex items-center justify-between pb-2 border-b border-slate-100">
                  <div>
                    <span className="text-[10px] font-mono text-slate-400 block">{s.feature_schema_id}</span>
                    <h3 className="text-sm font-bold text-slate-900">Version {s.schema_version}</h3>
                  </div>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded border font-semibold bg-indigo-50 text-indigo-700 border-indigo-200">
                    {s.feature_names.length} Features
                  </span>
                </div>

                <p className="text-xs text-slate-600 leading-relaxed">{s.description}</p>

                <div className="p-2.5 bg-slate-50 rounded-lg border border-slate-100 text-xs space-y-1">
                  <span className="font-semibold text-slate-700 block">Missing Value Policy:</span>
                  <p className="text-slate-500 font-mono text-[11px]">{s.missing_value_policy}</p>
                </div>

                <div className="space-y-1 pt-1">
                  <span className="text-xs font-semibold text-slate-700">Strict Feature Sequence:</span>
                  <div className="max-h-48 overflow-y-auto border border-slate-200 rounded-lg divide-y divide-slate-100 font-mono text-[11px]">
                    {s.feature_order.map((feat, idx) => (
                      <div key={feat} className="p-2 flex justify-between bg-white hover:bg-slate-50">
                        <span className="text-slate-800">
                          {idx + 1}. {feat}
                        </span>
                        <span className="text-slate-400">[{s.feature_units[feat] || "dimensionless"}]</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* =====================================================================
          MODEL REGISTRY VIEW
      ===================================================================== */}
      {activeTab === "models" && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4">
            {models.map((m) => (
              <div
                key={m.model_id}
                className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3"
              >
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2 border-b border-slate-100">
                  <div>
                    <span className="text-[10px] font-mono text-slate-400 block">{m.model_id}</span>
                    <h3 className="text-sm font-bold text-slate-900">{m.target_definition}</h3>
                  </div>
                  <span
                    className={`text-[10px] font-mono px-2 py-0.5 rounded border font-semibold ${
                      m.acceptance_status === "ACCEPTED_FOR_PRODUCTION"
                        ? "bg-emerald-100 text-emerald-800 border-emerald-200"
                        : "bg-amber-100 text-amber-800 border-amber-200"
                    }`}
                  >
                    {m.acceptance_status}
                  </span>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs bg-slate-50 p-3 rounded-lg border border-slate-100 font-mono">
                  <div>
                    <span className="text-slate-400 block text-[10px]">Algorithm:</span>
                    <span className="text-slate-800 font-semibold">{m.model_family}</span>
                  </div>
                  <div>
                    <span className="text-slate-400 block text-[10px]">Version:</span>
                    <span className="text-slate-800">{m.model_version}</span>
                  </div>
                  <div>
                    <span className="text-slate-400 block text-[10px]">Task Type:</span>
                    <span className="text-slate-800">{m.task_type}</span>
                  </div>
                  <div>
                    <span className="text-slate-400 block text-[10px]">Required Schema:</span>
                    <span className="text-indigo-600">{m.feature_schema_id}</span>
                  </div>
                </div>

                <div className="text-xs space-y-1 font-mono">
                  <div className="flex justify-between">
                    <span className="text-slate-500 font-sans">Artifact Location:</span>
                    <span className="text-slate-700">{m.artifact_location}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500 font-sans">SHA-256 Checksum:</span>
                    <span className="text-indigo-700 truncate max-w-md">{m.artifact_checksum}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500 font-sans">Calibration:</span>
                    <span className="text-amber-800 font-sans text-[11px] font-medium">{m.calibration_status}</span>
                  </div>
                </div>

                <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-[11px] text-slate-600">
                  <span className="font-semibold text-slate-800 block mb-1">Documented Limitations:</span>
                  <ul className="list-disc list-inside space-y-0.5 text-slate-500">
                    {m.known_limitations.map((lim, idx) => (
                      <li key={idx}>{lim}</li>
                    ))}
                  </ul>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* =====================================================================
          AUDIT LOG VIEW & CSV EXPORT
      ===================================================================== */}
      {activeTab === "audit_log" && (
        <div className="space-y-4">
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-100">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">In-Memory Process-Level Audit Records</h3>
                <p className="text-xs text-slate-500">
                  Request audit trails captured during the current runtime server process and frontend session.
                </p>
              </div>

              {sessionReadings.length > 0 && (
                <button
                  type="button"
                  onClick={handleExportCSV}
                  className="px-3 py-1.5 bg-indigo-600 hover:bg-indigo-700 text-white rounded-lg text-xs font-semibold flex items-center gap-1.5 transition shadow-xs"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Export Session CSV ({sessionReadings.length})</span>
                </button>
              )}
            </div>

            {/* In-Memory Persistence Disclaimer */}
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-600 flex items-start gap-2">
              <Clock className="w-4 h-4 text-slate-400 mt-0.5 flex-shrink-0" />
              <p className="leading-relaxed">
                <span className="font-semibold text-slate-700">Ephemeral In-Memory Audit Notice: </span>
                V2 API audit records are stored in volatile server memory (<code className="font-mono text-[11px] bg-slate-100 px-1 py-0.5 rounded">InferenceEngine._audit_records</code>). They provide process-level observability during active execution and are not persisted to durable database storage. All records reset upon backend service restart.
              </p>
            </div>

            {!canViewAuditTrail && (
              <div
                className="p-3 bg-amber-50 border border-amber-200 text-amber-800 rounded-lg text-xs flex items-center gap-2"
                data-testid="audit-role-notice"
              >
                <ShieldCheck className="w-4 h-4 flex-shrink-0 text-amber-600" />
                <span>
                  Server-side V2 audit log records require ADMIN role. Local session CSV export remains available when readings exist.
                </span>
              </div>
            )}

            {/* V2 API Audit Records Table */}
            {auditRecords.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600 text-[10px] uppercase font-mono border-b border-slate-200">
                    <tr>
                      <th className="py-2.5 px-3">Request ID</th>
                      <th className="py-2.5 px-3">Timestamp (UTC)</th>
                      <th className="py-2.5 px-3">Dataset ID</th>
                      <th className="py-2.5 px-3">Model ID</th>
                      <th className="py-2.5 px-3">Samples</th>
                      <th className="py-2.5 px-3 text-right">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {auditRecords.map((a) => (
                      <tr key={a.request_id} className="hover:bg-slate-50">
                        <td className="py-2 px-3 text-slate-800 truncate max-w-[120px]" title={a.request_id}>
                          {a.request_id.slice(0, 8)}...
                        </td>
                        <td className="py-2 px-3 text-slate-500">{a.timestamp.slice(0, 19).replace("T", " ")}</td>
                        <td className="py-2 px-3 text-indigo-700 font-medium">{a.dataset_id}</td>
                        <td className="py-2 px-3 text-slate-700 truncate max-w-[160px]" title={a.model_id}>
                          {a.model_id}
                        </td>
                        <td className="py-2 px-3 text-slate-600">{a.sample_count}</td>
                        <td className="py-2 px-3 text-right">
                          <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-emerald-100 text-emerald-800">
                            {a.validation_status}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="p-8 text-center text-slate-400 text-xs">
                No API v2 prediction records logged yet during this server session.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
