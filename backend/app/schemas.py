"""Pydantic schemas for VisionOps API requests and responses."""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class TargetType(str, Enum):
    PERSON = "person"
    VEHICLE = "vehicle"


class SimulatedVariantPreview(BaseModel):
    variant_name: str
    label: str
    description: str
    image_url: str


class WatchlistTarget(BaseModel):
    id: str
    name: str
    target_type: TargetType = TargetType.PERSON
    notes: str = ""
    reference_image_urls: list[str] = Field(default_factory=list)
    cctv_previews: list[SimulatedVariantPreview] = Field(default_factory=list)
    embedding_count: int = 0
    face_quality_score: float = 0.0
    created_at: str


class DetectionEvent(BaseModel):
    event_id: str
    target_id: str
    target_name: str
    track_id: int
    start_time_sec: float
    end_time_sec: float
    peak_similarity: float
    avg_similarity: float
    frame_count: int
    evidence_crop_url: str
    reference_thumb_url: str


class FrameTrackBox(BaseModel):
    track_id: int
    bbox: list[float]  # [x1, y1, x2, y2] normalized 0..1
    target_id: Optional[str] = None
    target_name: Optional[str] = None
    similarity: Optional[float] = None
    locked: bool = False


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class AnalysisOptions(BaseModel):
    similarity_threshold: float = Field(default=0.36, ge=0.15, le=0.85)
    frame_stride: int = Field(default=2, ge=1, le=10)
    simulate_cctv_look: bool = False
    show_background_tracks: bool = True
    target_ids: Optional[list[str]] = None


class AnalysisJob(BaseModel):
    job_id: str
    status: JobStatus
    progress: float = 0.0
    message: str = "Queued"
    video_filename: str = ""
    duration_sec: float = 0.0
    fps: float = 0.0
    total_frames: int = 0
    processed_frames: int = 0
    unique_tracks_seen: int = 0
    matches_found: int = 0
    annotated_video_url: Optional[str] = None
    events: list[DetectionEvent] = Field(default_factory=list)
    error: Optional[str] = None


class SystemStatus(BaseModel):
    status: str
    device: str
    face_engine_ready: bool
    tracker_ready: bool
    watchlist_count: int
    vehicle_support_status: str = "Phase 2 Ready (Architecture Enabled)"
