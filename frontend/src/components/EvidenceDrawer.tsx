import React from "react";
import { AlertTriangle, Clock, Crosshair, ShieldCheck } from "lucide-react";
import { AnalysisJob } from "../types";

interface EvidenceDrawerProps {
  activeJob: AnalysisJob | null;
  onSeek: (timeSec: number) => void;
}

export const EvidenceDrawer: React.FC<EvidenceDrawerProps> = ({
  activeJob,
  onSeek,
}) => {
  const formatTime = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  };

  const events = activeJob?.events || [];

  return (
    <aside className="flex flex-col gap-4 bg-[#0B111C] border border-slate-800/80 rounded-2xl p-4 h-full overflow-y-auto">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="p-2 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-400">
            <ShieldCheck className="w-4 h-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-white">
              Alert & Evidence Log
            </h2>
            <p className="text-[11px] text-slate-400">
              Side-by-side portrait vs CCTV match
            </p>
          </div>
        </div>
        <span className="text-xs font-mono px-2 py-0.5 rounded-full bg-slate-800 text-slate-300">
          {events.length} hits
        </span>
      </div>

      {!activeJob || activeJob.status !== "completed" ? (
        <div className="flex-1 flex flex-col items-center justify-center text-center px-4 py-12 border border-dashed border-slate-800 rounded-xl">
          <Crosshair className="w-7 h-7 text-slate-600 mb-2" />
          <p className="text-xs text-slate-400">
            Confirmed target detections and cropped CCTV verification frames will
            appear here after video analysis completes.
          </p>
        </div>
      ) : events.length === 0 ? (
        <div className="flex-1 flex flex-col items-center justify-center text-center px-4 py-12 border border-dashed border-slate-800 rounded-xl">
          <AlertTriangle className="w-7 h-7 text-amber-500/70 mb-2" />
          <p className="text-xs text-slate-300 font-medium mb-1">
            No Watchlist Matches Locked
          </p>
          <p className="text-[11px] text-slate-500">
            Try lowering the Match Threshold slider (e.g. 28%–32%) for extreme
            CCTV distance or angles.
          </p>
        </div>
      ) : (
        <div className="flex flex-col gap-3">
          {events.map((ev) => {
            const dwell = Math.max(0.1, ev.end_time_sec - ev.start_time_sec);
            const peakPct = Math.round(ev.peak_similarity * 100);
            return (
              <div
                key={ev.event_id}
                onClick={() => onSeek(ev.start_time_sec)}
                className="group cursor-pointer rounded-xl bg-[#070B12] border border-slate-800 hover:border-emerald-500/60 p-3 transition-all"
              >
                <div className="flex items-center justify-between mb-2.5">
                  <div className="flex items-center gap-2">
                    <span className="w-2 h-2 rounded-full bg-emerald-400" />
                    <span className="text-xs font-semibold text-white group-hover:text-emerald-300 transition-colors">
                      {ev.target_name}
                    </span>
                  </div>
                  <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400 border border-emerald-500/20">
                    {peakPct}% Peak
                  </span>
                </div>

                {/* Side-by-side comparison */}
                <div className="grid grid-cols-2 gap-2 mb-2.5">
                  <div className="rounded-lg overflow-hidden border border-slate-800 bg-[#0B111C]">
                    {ev.reference_thumb_url ? (
                      <img
                        src={ev.reference_thumb_url}
                        alt="Reference"
                        className="w-full h-24 object-cover"
                      />
                    ) : (
                      <div className="w-full h-24 bg-slate-900" />
                    )}
                    <div className="px-2 py-1 text-[10px] text-slate-400 text-center">
                      Enrolled Photo
                    </div>
                  </div>
                  <div className="rounded-lg overflow-hidden border border-emerald-500/30 bg-[#0B111C]">
                    <img
                      src={ev.evidence_crop_url}
                      alt="CCTV Match"
                      className="w-full h-24 object-cover"
                    />
                    <div className="px-2 py-1 text-[10px] text-emerald-400 text-center font-medium">
                      CCTV Capture
                    </div>
                  </div>
                </div>

                <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono">
                  <span className="flex items-center gap-1">
                    <Clock className="w-3 h-3 text-cyan-400" />
                    {formatTime(ev.start_time_sec)} → {formatTime(ev.end_time_sec)}
                  </span>
                  <span>
                    Track #{ev.track_id} • {dwell.toFixed(1)}s
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </aside>
  );
};
