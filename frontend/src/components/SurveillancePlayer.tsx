import React, { useRef, useState } from "react";
import {
  Activity,
  Film,
  Loader2,
  Play,
  Sliders,
  Upload,
  Video,
} from "lucide-react";
import { AnalysisJob, WatchlistTarget } from "../types";

interface SurveillancePlayerProps {
  targets: WatchlistTarget[];
  selectedTargetId: string | null;
  activeJob: AnalysisJob | null;
  videoRef: React.RefObject<HTMLVideoElement>;
  onStartAnalysis: (params: {
    file: File;
    similarityThreshold: number;
    frameStride: number;
    simulateCctvLook: boolean;
    showBackgroundTracks: boolean;
    targetIds?: string[];
  }) => Promise<void>;
  onSeek: (timeSec: number) => void;
}

export const SurveillancePlayer: React.FC<SurveillancePlayerProps> = ({
  targets,
  selectedTargetId,
  activeJob,
  videoRef,
  onStartAnalysis,
  onSeek,
}) => {
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [threshold, setThreshold] = useState(0.36);
  const [frameStride, setFrameStride] = useState(2);
  const [simulateCctvLook, setSimulateCctvLook] = useState(false);
  const [showBackgroundTracks, setShowBackgroundTracks] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const isProcessing =
    uploading ||
    activeJob?.status === "queued" ||
    activeJob?.status === "processing";

  const handleRun = async () => {
    if (!videoFile) return;
    setError(null);
    setUploading(true);
    try {
      await onStartAnalysis({
        file: videoFile,
        similarityThreshold: threshold,
        frameStride,
        simulateCctvLook,
        showBackgroundTracks,
        targetIds: selectedTargetId ? [selectedTargetId] : undefined,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start analysis");
    } finally {
      setUploading(false);
    }
  };

  const formatTime = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  };

  return (
    <section className="flex flex-col gap-4 bg-[#0B111C] border border-slate-800/80 rounded-2xl p-4 h-full">
      {/* Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-800/80">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-lg bg-cyan-500/10 border border-cyan-500/20 text-cyan-400">
            <Video className="w-4 h-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-white">
              Surveillance Feed Analyzer
            </h2>
            <p className="text-[11px] text-slate-400">
              {selectedTargetId
                ? "Filtering for selected target only"
                : `Scanning against all ${targets.length} enrolled target(s)`}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept="video/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0] || null;
              setVideoFile(f);
              setError(null);
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#070B12] hover:bg-slate-800 border border-slate-700 text-slate-200 transition-colors cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5 text-cyan-400" />
            <span className="max-w-[170px] truncate">
              {videoFile ? videoFile.name : "Upload CCTV Video"}
            </span>
          </button>

          <button
            type="button"
            disabled={!videoFile || targets.length === 0 || isProcessing}
            onClick={handleRun}
            className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 disabled:bg-slate-800 disabled:text-slate-500 text-slate-950 transition-colors cursor-pointer"
          >
            {isProcessing ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                Analyzing...
              </>
            ) : (
              <>
                <Play className="w-3.5 h-3.5 fill-current" />
                Run Detection
              </>
            )}
          </button>
        </div>
      </div>

      {/* Tuning Options Strip */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 bg-[#070B12] border border-slate-800/90 rounded-xl p-3">
        <div className="flex flex-col gap-1">
          <div className="flex items-center justify-between text-[11px]">
            <span className="flex items-center gap-1 text-slate-400">
              <Sliders className="w-3 h-3 text-cyan-400" />
              Match Threshold
            </span>
            <span className="font-mono text-cyan-400">
              {Math.round(threshold * 100)}%
            </span>
          </div>
          <input
            type="range"
            min={0.22}
            max={0.60}
            step={0.02}
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
            className="accent-cyan-400 cursor-pointer"
          />
        </div>

        <div className="flex flex-col gap-1">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-slate-400">Inference Speed (Stride)</span>
            <span className="font-mono text-slate-200">
              Every {frameStride} frame{frameStride > 1 ? "s" : ""}
            </span>
          </div>
          <input
            type="range"
            min={1}
            max={5}
            step={1}
            value={frameStride}
            onChange={(e) => setFrameStride(parseInt(e.target.value, 10))}
            className="accent-cyan-400 cursor-pointer"
          />
        </div>

        <div className="flex items-center justify-between gap-3 text-[11px]">
          <label className="flex items-center gap-1.5 cursor-pointer text-slate-300">
            <input
              type="checkbox"
              checked={simulateCctvLook}
              onChange={(e) => setSimulateCctvLook(e.target.checked)}
              className="accent-emerald-500 rounded"
            />
            Simulate CCTV Look
          </label>
          <label className="flex items-center gap-1.5 cursor-pointer text-slate-300">
            <input
              type="checkbox"
              checked={showBackgroundTracks}
              onChange={(e) => setShowBackgroundTracks(e.target.checked)}
              className="accent-emerald-500 rounded"
            />
            Show Crowd Boxes
          </label>
        </div>
      </div>

      {error && (
        <div className="text-xs text-rose-400 bg-rose-500/10 border border-rose-500/20 rounded-xl px-3 py-2">
          {error}
        </div>
      )}

      {/* Progress Bar when Active */}
      {activeJob && (activeJob.status === "queued" || activeJob.status === "processing") && (
        <div className="bg-[#070B12] border border-cyan-500/30 rounded-xl p-3">
          <div className="flex items-center justify-between text-xs mb-2">
            <span className="flex items-center gap-2 text-cyan-300 font-medium">
              <Activity className="w-3.5 h-3.5 animate-pulse" />
              {activeJob.message}
            </span>
            <span className="font-mono text-cyan-400">
              {Math.round(activeJob.progress * 100)}%
            </span>
          </div>
          <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all duration-300"
              style={{ width: `${Math.max(4, Math.round(activeJob.progress * 100))}%` }}
            />
          </div>
        </div>
      )}

      {activeJob?.status === "failed" && (
        <div className="text-xs text-rose-400 bg-rose-500/10 border border-rose-500/30 rounded-xl p-3">
          Processing failed: {activeJob.error || activeJob.message}
        </div>
      )}

      {/* Video Player Viewport */}
      <div className="relative flex-1 min-h-[320px] bg-[#05080E] border border-slate-800 rounded-xl overflow-hidden flex items-center justify-center">
        {activeJob?.status === "completed" && activeJob.annotated_video_url ? (
          <video
            ref={videoRef}
            key={activeJob.annotated_video_url}
            src={activeJob.annotated_video_url}
            controls
            playsInline
            className="w-full h-full max-h-[520px] object-contain bg-black"
          />
        ) : (
          <div className="text-center px-6 py-12 max-w-md">
            <Film className="w-10 h-10 mx-auto text-slate-700 mb-3" />
            <h3 className="text-sm font-medium text-slate-300 mb-1">
              Ready for CCTV Inference
            </h3>
            <p className="text-xs text-slate-500 leading-relaxed">
              1. Enroll target face photos on the left to build their CCTV-adapted
              embedding bank.
              <br />
              2. Upload a CCTV or crowd video above and click{" "}
              <span className="text-cyan-400 font-medium">Run Detection</span>.
            </p>
          </div>
        )}
      </div>

      {/* Interactive Detection Timeline */}
      {activeJob?.status === "completed" && activeJob.duration_sec > 0 && (
        <div className="bg-[#070B12] border border-slate-800 rounded-xl p-3">
          <div className="flex items-center justify-between text-[11px] text-slate-400 mb-2">
            <span className="font-medium text-slate-300">
              Detection Timeline (Click marker to jump)
            </span>
            <span className="font-mono">
              00:00 — {formatTime(activeJob.duration_sec)}
            </span>
          </div>
          <div className="relative h-6 bg-slate-900 rounded-lg border border-slate-800 overflow-hidden">
            {activeJob.events.map((ev) => {
              const leftPct = (ev.start_time_sec / activeJob.duration_sec) * 100;
              const widthPct = Math.max(
                2,
                ((ev.end_time_sec - ev.start_time_sec) / activeJob.duration_sec) * 100
              );
              return (
                <button
                  key={ev.event_id}
                  type="button"
                  onClick={() => onSeek(ev.start_time_sec)}
                  title={`${ev.target_name} (${formatTime(ev.start_time_sec)} - ${formatTime(ev.end_time_sec)})`}
                  className="absolute top-1 bottom-1 rounded bg-emerald-500/80 hover:bg-emerald-400 border border-emerald-300/60 transition-colors cursor-pointer"
                  style={{
                    left: `${Math.min(98, leftPct)}%`,
                    width: `${Math.min(100 - leftPct, widthPct)}%`,
                  }}
                />
              );
            })}
          </div>
        </div>
      )}

      {/* Telemetry Footer */}
      {activeJob?.status === "completed" && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
          <div className="bg-[#070B12] border border-slate-800 rounded-xl px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">
              Target Matches
            </div>
            <div className="text-base font-mono font-semibold text-emerald-400">
              {activeJob.matches_found}
            </div>
          </div>
          <div className="bg-[#070B12] border border-slate-800 rounded-xl px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">
              Unique Tracks
            </div>
            <div className="text-base font-mono font-semibold text-white">
              {activeJob.unique_tracks_seen}
            </div>
          </div>
          <div className="bg-[#070B12] border border-slate-800 rounded-xl px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">
              Video Duration
            </div>
            <div className="text-base font-mono font-semibold text-cyan-400">
              {activeJob.duration_sec.toFixed(1)}s
            </div>
          </div>
          <div className="bg-[#070B12] border border-slate-800 rounded-xl px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">
              Frames Processed
            </div>
            <div className="text-base font-mono font-semibold text-slate-200">
              {activeJob.processed_frames} / {activeJob.total_frames}
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
