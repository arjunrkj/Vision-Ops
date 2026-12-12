import React, { useEffect, useRef, useState } from "react";
import { Car, Cpu, ShieldAlert, Users } from "lucide-react";
import {
  deleteTarget,
  enrollPerson,
  fetchHealth,
  fetchJobStatus,
  fetchRecentJobs,
  fetchWatchlist,
  startVideoAnalysis,
} from "./api";
import { EnrollmentPanel } from "./components/EnrollmentPanel";
import { EvidenceDrawer } from "./components/EvidenceDrawer";
import { SurveillancePlayer } from "./components/SurveillancePlayer";
import { VehicleRoadmapPanel } from "./components/VehicleRoadmapPanel";
import { AnalysisJob, SystemStatus, WatchlistTarget } from "./types";

export function App() {
  const [activeTab, setActiveTab] = useState<"person" | "vehicle">("person");
  const [health, setHealth] = useState<SystemStatus | null>(null);
  const [targets, setTargets] = useState<WatchlistTarget[]>([]);
  const [selectedTargetId, setSelectedTargetId] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<AnalysisJob | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  const loadInitial = async () => {
    try {
      const [h, wl, jobs] = await Promise.all([
        fetchHealth(),
        fetchWatchlist(),
        fetchRecentJobs(),
      ]);
      setHealth(h);
      setTargets(wl);
      if (jobs.length > 0 && !activeJob) {
        setActiveJob(jobs[0]);
      }
    } catch {
      // backend starting up
    }
  };

  useEffect(() => {
    loadInitial();
  }, []);

  // Poll active processing job
  useEffect(() => {
    if (
      !activeJob ||
      (activeJob.status !== "queued" && activeJob.status !== "processing")
    ) {
      return;
    }
    const timer = window.setInterval(async () => {
      try {
        const updated = await fetchJobStatus(activeJob.job_id);
        setActiveJob(updated);
      } catch {
        // transient network hiccup
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status]);

  const handleEnroll = async (name: string, notes: string, files: File[]) => {
    const created = await enrollPerson(name, notes, files);
    setTargets((prev) => [...prev, created]);
    const h = await fetchHealth();
    setHealth(h);
  };

  const handleDeleteTarget = async (id: string) => {
    await deleteTarget(id);
    setTargets((prev) => prev.filter((t) => t.id !== id));
    if (selectedTargetId === id) setSelectedTargetId(null);
  };

  const handleStartAnalysis = async (params: {
    file: File;
    similarityThreshold: number;
    frameStride: number;
    simulateCctvLook: boolean;
    showBackgroundTracks: boolean;
    targetIds?: string[];
  }) => {
    const job = await startVideoAnalysis(params);
    setActiveJob(job);
  };

  const handleSeek = (timeSec: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = Math.max(0, timeSec);
      videoRef.current.play().catch(() => {});
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#070B12] text-slate-100">
      {/* Top SOC Header */}
      <header className="border-b border-slate-800/90 bg-[#0B111C]/90 backdrop-blur px-5 py-3">
        <div className="max-w-[1600px] mx-auto flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-emerald-500 to-cyan-500 flex items-center justify-center text-slate-950 shadow-lg shadow-emerald-500/15">
              <ShieldAlert className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white">
                  VISIONOPS
                </h1>
                <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/25">
                  Investor Demo
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                CCTV-Adapted Identity & Surveillance Intelligence
              </p>
            </div>
          </div>

          {/* Mode Tabs */}
          <div className="flex items-center gap-1 bg-[#070B12] p-1 rounded-xl border border-slate-800">
            <button
              type="button"
              onClick={() => setActiveTab("person")}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                activeTab === "person"
                  ? "bg-slate-800 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Users className="w-3.5 h-3.5 text-emerald-400" />
              Person Surveillance
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("vehicle")}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                activeTab === "vehicle"
                  ? "bg-slate-800 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Car className="w-3.5 h-3.5 text-amber-400" />
              Vehicle Re-ID (Phase 2)
            </button>
          </div>

          {/* Compute Status */}
          <div className="flex items-center gap-3 text-xs">
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#070B12] border border-slate-800 font-mono text-[11px]">
              <Cpu className="w-3.5 h-3.5 text-cyan-400" />
              <span className="text-slate-300">
                {health?.device || "Connecting..."}
              </span>
            </div>
            <div className="flex items-center gap-1.5 text-[11px] text-emerald-400 font-mono">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              ONLINE
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1600px] w-full mx-auto p-4">
        {activeTab === "person" ? (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 h-full lg:min-h-[calc(100vh-105px)]">
            <div className="lg:col-span-3">
              <EnrollmentPanel
                targets={targets}
                selectedTargetId={selectedTargetId}
                onSelectTarget={setSelectedTargetId}
                onEnroll={handleEnroll}
                onDelete={handleDeleteTarget}
              />
            </div>

            <div className="lg:col-span-6">
              <SurveillancePlayer
                targets={targets}
                selectedTargetId={selectedTargetId}
                activeJob={activeJob}
                videoRef={videoRef}
                onStartAnalysis={handleStartAnalysis}
                onSeek={handleSeek}
              />
            </div>

            <div className="lg:col-span-3">
              <EvidenceDrawer activeJob={activeJob} onSeek={handleSeek} />
            </div>
          </div>
        ) : (
          <VehicleRoadmapPanel />
        )}
      </main>
    </div>
  );
}

export default App;
