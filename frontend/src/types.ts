export interface SimulatedVariantPreview {
  variant_name: string;
  label: string;
  description: string;
  image_url: string;
}

export interface WatchlistTarget {
  id: string;
  name: string;
  target_type: "person" | "vehicle";
  notes: string;
  reference_image_urls: string[];
  cctv_previews: SimulatedVariantPreview[];
  embedding_count: number;
  face_quality_score: number;
  created_at: string;
}

export interface DetectionEvent {
  event_id: string;
  target_id: string;
  target_name: string;
  track_id: number;
  start_time_sec: number;
  end_time_sec: number;
  peak_similarity: number;
  avg_similarity: number;
  frame_count: number;
  evidence_crop_url: string;
  reference_thumb_url: string;
}

export type JobStatus = "queued" | "processing" | "completed" | "failed";

export interface AnalysisJob {
  job_id: string;
  status: JobStatus;
  progress: number;
  message: string;
  video_filename: string;
  duration_sec: number;
  fps: number;
  total_frames: number;
  processed_frames: number;
  unique_tracks_seen: number;
  matches_found: number;
  annotated_video_url: string | null;
  events: DetectionEvent[];
  error: string | null;
}

export interface SystemStatus {
  status: string;
  device: string;
  face_engine_ready: boolean;
  tracker_ready: boolean;
  watchlist_count: number;
  vehicle_support_status: string;
}
