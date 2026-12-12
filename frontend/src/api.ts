import { AnalysisJob, SystemStatus, WatchlistTarget } from "./types";

const API_BASE = "/api";

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) {
        message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // ignore non-JSON body
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<SystemStatus> {
  const res = await fetch(`${API_BASE}/health`);
  return handleJson<SystemStatus>(res);
}

export async function fetchWatchlist(): Promise<WatchlistTarget[]> {
  const res = await fetch(`${API_BASE}/watchlist`);
  return handleJson<WatchlistTarget[]>(res);
}

export async function enrollPerson(
  name: string,
  notes: string,
  files: File[]
): Promise<WatchlistTarget> {
  const form = new FormData();
  form.append("name", name);
  form.append("notes", notes);
  files.forEach((f) => form.append("files", f));

  const res = await fetch(`${API_BASE}/watchlist/person`, {
    method: "POST",
    body: form,
  });
  return handleJson<WatchlistTarget>(res);
}

export async function deleteTarget(targetId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/watchlist/${targetId}`, {
    method: "DELETE",
  });
  await handleJson<{ deleted: boolean }>(res);
}

export async function startVideoAnalysis(params: {
  file: File;
  similarityThreshold: number;
  frameStride: number;
  simulateCctvLook: boolean;
  showBackgroundTracks: boolean;
  targetIds?: string[];
}): Promise<AnalysisJob> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("similarity_threshold", String(params.similarityThreshold));
  form.append("frame_stride", String(params.frameStride));
  form.append("simulate_cctv_look", String(params.simulateCctvLook));
  form.append("show_background_tracks", String(params.showBackgroundTracks));
  if (params.targetIds && params.targetIds.length > 0) {
    form.append("target_ids", JSON.stringify(params.targetIds));
  }

  const res = await fetch(`${API_BASE}/videos/analyze`, {
    method: "POST",
    body: form,
  });
  return handleJson<AnalysisJob>(res);
}

export async function fetchJobStatus(jobId: string): Promise<AnalysisJob> {
  const res = await fetch(`${API_BASE}/videos/jobs/${jobId}`);
  return handleJson<AnalysisJob>(res);
}

export async function fetchRecentJobs(): Promise<AnalysisJob[]> {
  const res = await fetch(`${API_BASE}/videos/jobs`);
  return handleJson<AnalysisJob[]>(res);
}
