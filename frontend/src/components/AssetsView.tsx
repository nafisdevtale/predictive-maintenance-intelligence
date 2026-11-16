"use client";

import React, { useState } from "react";
import { OverviewResponse } from "@/lib/api";
import {
  Layers,
  Wrench,
  ShieldCheck,
  AlertTriangle,
  Cpu,
  Radio,
  Server,
  Info,
  Activity,
  Gauge,
  Zap,
} from "lucide-react";

interface AssetsViewProps {
  overview: OverviewResponse | null;
  activeTrack?: "ai4i" | "cwru" | "live" | "operational";
  onTrackChange?: (track: "ai4i" | "cwru" | "live" | "operational") => void;
}

export function AssetsView({
  overview,
  activeTrack = "ai4i",
  onTrackChange,
}: AssetsViewProps) {
  // Dynamically resolve variant metrics from backend overview data
  const getVariantData = (variantType: string) => {
    if (!overview?.quality_variants) return null;
    const entry = Object.entries(overview.quality_variants).find(([key]) =>
      key.trim().startsWith(variantType)
    );
    return entry ? entry[1] : null;
  };

  const lData = getVariantData("L");
  const mData = getVariantData("M");
  const hData = getVariantData("H");

  const ai4iVariants = [
    {
      type: "L",
      name: "Type L (Low Quality Variant)",
      badge: "Standard Duty",
      badgeColor: "bg-blue-100 text-blue-800 border-blue-200",
      share: lData ? `${lData.pct.toFixed(2)}%` : "--",
      count: lData ? `${lData.count.toLocaleString()} units` : "--",
      empiricalFailureRate: "3.92%",
      failureCount: 235,
      toolWearFactor: "Standard wear rate (1.0x)",
      replacementCycle: "200 min",
      description: "High-volume serial production variant with standard metallurgy and higher vulnerability to tool wear under elevated mechanical loads.",
      primaryFailureMode: "Tool Wear (TWF) & Overstrain (OSF)",
      speedRange: "1,168 - 2,886 rpm",
      maxTorque: "76.6 Nm",
    },
    {
      type: "M",
      name: "Type M (Medium Quality Variant)",
      badge: "Medium Duty",
      badgeColor: "bg-indigo-100 text-indigo-800 border-indigo-200",
      share: mData ? `${mData.pct.toFixed(2)}%` : "--",
      count: mData ? `${mData.count.toLocaleString()} units` : "--",
      empiricalFailureRate: "2.77%",
      failureCount: 83,
      toolWearFactor: "Balanced wear rate (0.8x)",
      replacementCycle: "220 min",
      description: "Intermediate quality tier designed for precision engineering applications with balanced heat dissipation and power tolerance.",
      primaryFailureMode: "Power Failure (PWF) & Heat Dissipation (HDF)",
      speedRange: "1,168 - 2,886 rpm",
      maxTorque: "76.6 Nm",
    },
    {
      type: "H",
      name: "Type H (High Quality Variant)",
      badge: "Heavy Duty",
      badgeColor: "bg-purple-100 text-purple-800 border-purple-200",
      share: hData ? `${hData.pct.toFixed(2)}%` : "--",
      count: hData ? `${hData.count.toLocaleString()} units` : "--",
      empiricalFailureRate: "2.09%",
      failureCount: 21,
      toolWearFactor: "Hardened carbide wear rate (0.6x)",
      replacementCycle: "240 min",
      description: "Premium aerospace/critical tolerance variant with superior thermal resistance and lower overall failure incidence under sustained load.",
      primaryFailureMode: "Heat Dissipation (HDF) at peak speeds",
      speedRange: "1,168 - 2,886 rpm",
      maxTorque: "76.6 Nm",
    },
  ];

  const cwruAssets = [
    {
      id: "CWRU-MOT-01",
      name: "Reliance 2 HP Electric Motor Test Rig",
      type: "Drive Motor System",
      badge: "Experimental Rig",
      badgeColor: "bg-amber-100 text-amber-800 border-amber-200",
      powerRating: "2 hp (1.5 kW)",
      speedRange: "1,730 - 1,797 rpm",
      operatingLoads: "0, 1, 2, 3 HP",
      bearingType: "SKF 6205-2RS JEM Deep Groove Ball",
      samplingRate: "12,000 samples/sec (Drive-End)",
      defectSeverities: "0.007\", 0.014\", 0.021\" EDM pits",
      compatibleModels: "cwru_bearing_fault_4class_rf_v1, cwru_bearing_fault_3class_rf_v1",
      description: "Rigid horizontal motor test bed with dynamometer torque coupling used to generate standard seeded-fault vibration benchmarks.",
    },
    {
      id: "CWRU-BRG-DE",
      name: "Drive-End (DE) Test Bearing Assembly",
      type: "Rolling Element Bearing",
      badge: "Instrumented",
      badgeColor: "bg-blue-100 text-blue-800 border-blue-200",
      powerRating: "Coupled to 2 hp drive shaft",
      speedRange: "1,730 - 1,797 rpm",
      operatingLoads: "0 to 3 HP dynamic loading",
      bearingType: "SKF 6205-2RS (Pitch Dia: 39.04mm, 9 Balls, Dia: 7.94mm)",
      samplingRate: "12 kHz Drive-End Accelerometer",
      defectSeverities: "Inner Race, Ball, Outer Race (Centered/Orthogonal/Opposite)",
      compatibleModels: "cwru_time_freq_16feat_v1 Schema",
      description: "Primary diagnostic target bearing seeded with electro-discharge machining (EDM) surface defects to simulate fatigue spalling.",
    },
    {
      id: "CWRU-BRG-FE",
      name: "Fan-End (FE) Support Bearing Assembly",
      type: "Auxiliary Bearing",
      badge: "Load Support",
      badgeColor: "bg-slate-100 text-slate-700 border-slate-200",
      powerRating: "Opposite drive end",
      speedRange: "1,730 - 1,797 rpm",
      operatingLoads: "Radial support baseline",
      bearingType: "SKF 6203-2RS JEM (Pitch Dia: 28.5mm, 8 Balls)",
      samplingRate: "12 kHz Fan-End Accelerometer",
      defectSeverities: "Baseline unseeded / auxiliary recordings",
      compatibleModels: "Monitoring & Reference Only",
      description: "Fan-side bearing providing structural support; accelerometer channels are isolated from drive-end fault classifiers.",
    },
  ];

  return (
    <div className="space-y-6">
      {/* Header and Track Switcher */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Layers className="w-5 h-5 text-indigo-600" />
            <h2 className="text-base font-bold text-slate-900">Benchmark Dataset &amp; Test Rig Specifications</h2>
          </div>
          <p className="text-xs text-slate-500 mt-1 max-w-3xl leading-relaxed">
            {activeTrack === "ai4i"
              ? "Dataset product quality variants (Type L, M, H) in the synthetic UCI AI4I 2020 benchmark. These represent product quality tiers across 10,000 synthetic records, not individually registered physical machines."
              : "Academic test stand hardware specifications for the Case Western Reserve University Bearing Data Center. Represents reference test-bench equipment, not user-owned operational assets."}
          </p>
        </div>

        <div className="flex items-center bg-slate-100 p-1 rounded-lg border border-slate-200 text-xs">
          <button
            type="button"
            onClick={() => onTrackChange && onTrackChange("ai4i")}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTrack === "ai4i"
                ? "bg-white text-indigo-700 shadow-xs font-semibold"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            AI4I Quality Variants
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
            CWRU Test Rig Hardware
          </button>
        </div>
      </div>

      {/* =====================================================================
          AI4I MILLING ASSETS
      ===================================================================== */}
      {activeTrack === "ai4i" && (
        <div className="space-y-4">
          <div className="p-3.5 bg-blue-50/70 border border-blue-200 rounded-xl text-xs text-blue-900 flex items-start gap-2.5">
            <Info className="w-4 h-4 text-blue-600 mt-0.5 flex-shrink-0" />
            <div className="leading-relaxed">
              <span className="font-semibold">Synthetic Benchmark Data Architecture: </span>
              In the UCI AI4I 2020 benchmark, <code className="font-mono bg-blue-100 px-1 py-0.5 rounded text-blue-900">Type</code> denotes product quality variants (L = Low, M = Medium, H = High) manufactured with differing tool wear factors and tolerances. These variants do not represent three independently deployed physical milling centers.
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {ai4iVariants.map((v) => (
            <div
              key={v.type}
              className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col justify-between space-y-4 hover:border-slate-300 transition"
            >
              <div>
                <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                  <span className="text-xs font-bold text-slate-900">{v.name}</span>
                  <span className={`text-[10px] font-mono px-2 py-0.5 rounded border font-semibold ${v.badgeColor}`}>
                    {v.badge}
                  </span>
                </div>

                <p className="text-xs text-slate-600 mt-3 leading-relaxed">{v.description}</p>

                <div className="mt-4 space-y-2 text-xs border-t border-slate-100 pt-3">
                  <div className="flex justify-between">
                    <span className="text-slate-500">Fleet Share:</span>
                    <span className="font-semibold text-slate-800">{v.share} ({v.count})</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Failure Proportion:</span>
                    <span className="font-semibold text-rose-600">{v.empiricalFailureRate} ({v.failureCount} events)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Tool Wear Limit:</span>
                    <span className="font-mono text-slate-700">{v.replacementCycle}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Speed Range:</span>
                    <span className="font-mono text-slate-700">{v.speedRange}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Max Torque:</span>
                    <span className="font-mono text-slate-700">{v.maxTorque}</span>
                  </div>
                </div>
              </div>

              <div className="p-2.5 bg-slate-50 rounded-lg border border-slate-100 text-[11px] text-slate-600">
                <span className="font-semibold text-slate-700">Primary Failure Risk:</span>
                <p className="text-slate-500 mt-0.5">{v.primaryFailureMode}</p>
              </div>
            </div>
          ))}
          </div>
        </div>
      )}

      {/* =====================================================================
          CWRU BEARING ASSETS
      ===================================================================== */}
      {activeTrack === "cwru" && (
        <div className="space-y-4">
          <div className="p-3.5 bg-amber-50/80 border border-amber-200 rounded-xl text-xs text-amber-900 flex items-start gap-2.5">
            <Info className="w-4 h-4 text-amber-600 mt-0.5 flex-shrink-0" />
            <div className="leading-relaxed">
              <span className="font-semibold">Academic Test Rig Provenance: </span>
              The physical assets below correspond to the Case Western Reserve University (CWRU) motor test rig (Loparo, 2003). They describe reference hardware utilized to generate public vibration benchmark recordings. They are not active industrial equipment registered or operated by this platform.
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {cwruAssets.map((asset) => (
            <div
              key={asset.id}
              className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col justify-between space-y-4 hover:border-slate-300 transition"
            >
              <div>
                <div className="flex items-center justify-between pb-3 border-b border-slate-100">
                  <div>
                    <span className="text-[10px] font-mono text-slate-400 block">{asset.id}</span>
                    <span className="text-xs font-bold text-slate-900">{asset.name}</span>
                  </div>
                  <span className={`text-[10px] font-mono px-2 py-0.5 rounded border font-semibold ${asset.badgeColor}`}>
                    {asset.badge}
                  </span>
                </div>

                <p className="text-xs text-slate-600 mt-3 leading-relaxed">{asset.description}</p>

                <div className="mt-4 space-y-2 text-xs border-t border-slate-100 pt-3">
                  <div className="flex justify-between">
                    <span className="text-slate-500">Power Rating:</span>
                    <span className="font-semibold text-slate-800">{asset.powerRating}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Speed Range:</span>
                    <span className="font-mono text-slate-700">{asset.speedRange}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Bearing Geometry:</span>
                    <span className="font-mono text-slate-700 text-[11px] text-right max-w-[180px] truncate" title={asset.bearingType}>
                      {asset.bearingType}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">DAQ Rate:</span>
                    <span className="font-mono text-slate-700">{asset.samplingRate}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Defect Depths:</span>
                    <span className="font-mono text-slate-700">{asset.defectSeverities}</span>
                  </div>
                </div>
              </div>

              <div className="p-2.5 bg-slate-50 rounded-lg border border-slate-100 text-[11px] text-slate-600">
                <span className="font-semibold text-slate-700">Compatible Models:</span>
                <p className="text-slate-500 font-mono text-[10px] mt-0.5 truncate" title={asset.compatibleModels}>
                  {asset.compatibleModels}
                </p>
              </div>
            </div>
          ))}
          </div>
        </div>
      )}
    </div>
  );
}
