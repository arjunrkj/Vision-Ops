import React from "react";
import { Car, Cpu, ScanLine, Shield } from "lucide-react";

export const VehicleRoadmapPanel: React.FC = () => {
  return (
    <div className="max-w-4xl mx-auto my-6 bg-[#0B111C] border border-slate-800 rounded-2xl p-6">
      <div className="flex items-center justify-between pb-4 border-b border-slate-800 mb-6">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/20 text-amber-400">
            <Car className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-white">
              Vehicle Watchlist — Dual-Mode Re-ID & ANPR (Phase 2)
            </h2>
            <p className="text-xs text-slate-400">
              Built on the same YOLO11 + ByteTrack engine already running in V1
            </p>
          </div>
        </div>
        <span className="text-xs font-mono px-2.5 py-1 rounded-full bg-amber-500/10 text-amber-400 border border-amber-500/20">
          NEXT MILESTONE
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="p-4 rounded-xl bg-[#070B12] border border-slate-800">
          <Cpu className="w-5 h-5 text-cyan-400 mb-2.5" />
          <h3 className="text-sm font-semibold text-white mb-1">
            1. Visual Vehicle Re-ID
          </h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            Upload 1–3 photos of any car, truck, or bike. DINOv2 / CLIP visual
            embeddings match the exact vehicle body & color even when the plate
            is unreadable or angled away.
          </p>
        </div>

        <div className="p-4 rounded-xl bg-[#070B12] border border-slate-800">
          <ScanLine className="w-5 h-5 text-emerald-400 mb-2.5" />
          <h3 className="text-sm font-semibold text-white mb-1">
            2. Fuzzy License Plate OCR
          </h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            License plate localization + PaddleOCR / FastALPR with CCTV error
            tolerance (0/O, 1/I, 8/B confusion scoring) for reliable match
            alerts.
          </p>
        </div>

        <div className="p-4 rounded-xl bg-[#070B12] border border-slate-800">
          <Shield className="w-5 h-5 text-amber-400 mb-2.5" />
          <h3 className="text-sm font-semibold text-white mb-1">
            3. Unified Person + Vehicle Tracking
          </h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            Single-pass inference tracks both persons and vehicles simultaneously
            with persistent IDs, entry/exit timestamps, and multi-camera
            correlation.
          </p>
        </div>
      </div>
    </div>
  );
};
