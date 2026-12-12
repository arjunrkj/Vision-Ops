import React, { useRef, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Eye,
  Loader2,
  Plus,
  Sparkles,
  Trash2,
  Upload,
  UserCheck,
} from "lucide-react";
import { WatchlistTarget } from "../types";

interface EnrollmentPanelProps {
  targets: WatchlistTarget[];
  selectedTargetId: string | null;
  onSelectTarget: (id: string | null) => void;
  onEnroll: (name: string, notes: string, files: File[]) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
}

export const EnrollmentPanel: React.FC<EnrollmentPanelProps> = ({
  targets,
  selectedTargetId,
  onSelectTarget,
  onEnroll,
  onDelete,
}) => {
  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedSimId, setExpandedSimId] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || files.length === 0) return;
    setError(null);
    setSubmitting(true);
    try {
      await onEnroll(name.trim(), notes.trim(), files);
      setName("");
      setNotes("");
      setFiles([]);
      if (fileInputRef.current) fileInputRef.current.value = "";
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to enroll target");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <aside className="flex flex-col gap-4 bg-[#0B111C] border border-slate-800/80 rounded-2xl p-4 h-full overflow-y-auto">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="p-2 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-emerald-400">
            <UserCheck className="w-4 h-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-white tracking-tight">
              Target Watchlist
            </h2>
            <p className="text-[11px] text-slate-400">
              Upload portraits → synthesize CCTV features
            </p>
          </div>
        </div>
        <span className="text-xs font-mono px-2 py-0.5 rounded-full bg-slate-800 text-slate-300">
          {targets.length} enrolled
        </span>
      </div>

      {/* Enrollment Form */}
      <form
        onSubmit={handleSubmit}
        className="flex flex-col gap-3 p-3.5 rounded-xl bg-[#070B12] border border-slate-800"
      >
        <div className="flex items-center gap-1.5 text-xs font-medium text-emerald-400">
          <Plus className="w-3.5 h-3.5" />
          <span>Enroll Target Person</span>
        </div>

        <input
          type="text"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="Target Name (e.g., Keanu Reeves)"
          className="w-full px-3 py-2 text-xs rounded-lg bg-[#0F172A] border border-slate-700/80 text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500"
          required
        />

        <input
          type="text"
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="Context note (optional, e.g. VIP / Demo Subject)"
          className="w-full px-3 py-2 text-xs rounded-lg bg-[#0F172A] border border-slate-700/80 text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500"
        />

        <div
          onClick={() => fileInputRef.current?.click()}
          className="cursor-pointer border border-dashed border-slate-700 hover:border-emerald-500/70 rounded-xl p-3 text-center transition-colors bg-[#0B111C]/70"
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => setFiles(Array.from(e.target.files || []).slice(0, 6))}
          />
          <Upload className="w-4 h-4 mx-auto text-slate-400 mb-1" />
          {files.length > 0 ? (
            <p className="text-xs text-emerald-400 font-medium">
              {files.length} photo{files.length > 1 ? "s" : ""} selected
            </p>
          ) : (
            <p className="text-[11px] text-slate-400">
              Select 1–5 clear face photos (JPG/PNG)
            </p>
          )}
        </div>

        {error && (
          <div className="text-[11px] text-rose-400 bg-rose-500/10 border border-rose-500/20 rounded-lg px-2.5 py-2">
            {error}
          </div>
        )}

        <button
          type="submit"
          disabled={submitting || !name.trim() || files.length === 0}
          className="flex items-center justify-center gap-2 w-full py-2 px-3 rounded-lg text-xs font-semibold bg-emerald-500 hover:bg-emerald-400 disabled:bg-slate-800 disabled:text-slate-500 text-slate-950 transition-colors cursor-pointer"
        >
          {submitting ? (
            <>
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Learning Face & Simulating CCTV...
            </>
          ) : (
            <>
              <Sparkles className="w-3.5 h-3.5" />
              Enroll & Simulate CCTV
            </>
          )}
        </button>
      </form>

      {/* Enrolled Targets List */}
      <div className="flex flex-col gap-2.5">
        {targets.length === 0 ? (
          <div className="text-center py-8 px-3 border border-dashed border-slate-800 rounded-xl">
            <Camera className="w-6 h-6 mx-auto text-slate-600 mb-2" />
            <p className="text-xs text-slate-400">
              No targets enrolled yet. Upload face photos above to generate CCTV embeddings.
            </p>
          </div>
        ) : (
          targets.map((target) => {
            const isExpanded = expandedSimId === target.id || targets.length === 1;
            const isSelected = selectedTargetId === target.id;
            return (
              <div
                key={target.id}
                className={`rounded-xl border transition-all ${
                  isSelected
                    ? "bg-[#0F172A] border-emerald-500/60"
                    : "bg-[#070B12] border-slate-800 hover:border-slate-700"
                }`}
              >
                <div
                  onClick={() =>
                    onSelectTarget(isSelected ? null : target.id)
                  }
                  className="flex items-center gap-3 p-3 cursor-pointer"
                >
                  <img
                    src={target.reference_image_urls[0]}
                    alt={target.name}
                    className="w-11 h-11 rounded-lg object-cover border border-slate-700 shrink-0"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <span className="text-xs font-semibold text-white truncate">
                        {target.name}
                      </span>
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    </div>
                    <p className="text-[11px] text-slate-400 truncate">
                      {target.embedding_count} CCTV-adapted vectors • Q:{" "}
                      {Math.round(target.face_quality_score * 100)}%
                    </p>
                  </div>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      title="Toggle CCTV Domain Simulation Preview"
                      onClick={(e) => {
                        e.stopPropagation();
                        setExpandedSimId(
                          expandedSimId === target.id ? null : target.id
                        );
                      }}
                      className="p-1.5 rounded-lg text-slate-400 hover:text-cyan-400 hover:bg-slate-800 transition-colors"
                    >
                      <Eye className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      title="Remove target"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDelete(target.id);
                      }}
                      className="p-1.5 rounded-lg text-slate-400 hover:text-rose-400 hover:bg-slate-800 transition-colors"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                {/* CCTV Domain Adaptation Lab Preview */}
                {isExpanded && target.cctv_previews.length > 0 && (
                  <div className="px-3 pb-3 pt-1 border-t border-slate-800/80">
                    <div className="flex items-center justify-between mb-2">
                      <span className="text-[10px] font-mono uppercase tracking-wider text-cyan-400">
                        CCTV Domain Adaptation Lab
                      </span>
                      <span className="text-[10px] text-slate-500">
                        4 simulated feeds indexed
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      {target.cctv_previews.map((sim) => (
                        <div
                          key={sim.variant_name}
                          className="rounded-lg overflow-hidden border border-slate-800 bg-[#0B111C]"
                          title={sim.description}
                        >
                          <img
                            src={sim.image_url}
                            alt={sim.label}
                            className="w-full h-20 object-cover"
                          />
                          <div className="px-2 py-1 text-[10px] font-medium text-slate-300 truncate">
                            {sim.label}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
};
