"""VisionOps FastAPI application serving API endpoints, media assets, and React SPA."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from typing import Optional
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

from app.config import settings
from app.schemas import (
    AnalysisJob,
    AnalysisOptions,
    JobStatus,
    SystemStatus,
    WatchlistTarget,
)
from app.services.cctv_augmentor import generate_cctv_preview_images
from app.services.face_engine import FaceEngine
from app.services.video_pipeline import VideoProcessor
from app.services.watchlist import WatchlistStore


app = FastAPI(title=settings.app_name, version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

watchlist_store = WatchlistStore()
face_engine = FaceEngine()
video_processor = VideoProcessor(watchlist=watchlist_store, face_engine=face_engine)

_executor = ThreadPoolExecutor(max_workers=2)
_jobs_lock = threading.RLock()
_jobs: dict[str, AnalysisJob] = {}


# Static media mounts for uploaded watchlists, processed outputs, and sample packs
app.mount(
    "/media/watchlist",
    StaticFiles(directory=str(settings.watchlist_dir)),
    name="media_watchlist",
)
app.mount(
    "/media/outputs",
    StaticFiles(directory=str(settings.outputs_dir)),
    name="media_outputs",
)
app.mount(
    "/media/samples",
    StaticFiles(directory=str(settings.samples_dir)),
    name="media_samples",
)


def _decode_upload_image(raw_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@app.get(f"{settings.api_prefix}/health", response_model=SystemStatus)
def get_health() -> SystemStatus:
    return SystemStatus(
        status="ok",
        device=face_engine.device_label,
        face_engine_ready=face_engine.is_ready,
        tracker_ready=True,
        watchlist_count=len(watchlist_store.list_targets()),
    )


@app.get(f"{settings.api_prefix}/watchlist", response_model=list[WatchlistTarget])
def list_watchlist() -> list[WatchlistTarget]:
    return watchlist_store.list_targets()


@app.post(f"{settings.api_prefix}/watchlist/person", response_model=WatchlistTarget)
async def enroll_person(
    name: str = Form(...),
    notes: str = Form(""),
    files: list[UploadFile] = File(...),
) -> WatchlistTarget:
    if not name.strip():
        raise HTTPException(status_code=400, detail="Target name is required.")
    if not files:
        raise HTTPException(status_code=400, detail="At least one photo is required.")

    images_bgr: list[np.ndarray] = []
    for file in files[:8]:
        content = await file.read()
        img = _decode_upload_image(content)
        if img is not None:
            images_bgr.append(img)

    if not images_bgr:
        raise HTTPException(status_code=400, detail="No readable images were uploaded.")

    embeddings, primary_bbox, avg_quality = face_engine.extract_enrollment_embeddings(
        images_bgr
    )
    if not embeddings:
        raise HTTPException(
            status_code=422,
            detail="No clear face detected in the uploaded photos. Please upload a clearer front or 3/4 portrait.",
        )

    previews_raw = generate_cctv_preview_images(images_bgr[0], face_bbox=primary_bbox)
    preview_items = [
        (spec.name, spec.label, spec.description, img) for spec, img in previews_raw
    ]

    return watchlist_store.create_person_target(
        name=name,
        notes=notes,
        reference_images_bgr=images_bgr,
        embeddings_list=embeddings,
        preview_items=preview_items,
        face_quality_score=avg_quality,
    )


@app.delete(f"{settings.api_prefix}/watchlist/{{target_id}}")
def delete_watchlist_target(target_id: str) -> dict:
    deleted = watchlist_store.delete_target(target_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Target not found.")
    return {"deleted": True, "target_id": target_id}


def _run_analysis_job(job_id: str, video_path: Path, options: AnalysisOptions) -> None:
    def _update_progress(
        progress: float, msg: str, processed_frames: int, unique_tracks: int
    ) -> None:
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job:
                job.status = JobStatus.PROCESSING
                job.progress = round(progress, 3)
                job.message = msg
                job.processed_frames = processed_frames
                job.unique_tracks_seen = unique_tracks

    try:
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job:
                job.status = JobStatus.PROCESSING
                job.progress = 0.03
                job.message = "Loading YOLO11 + InsightFace surveillance pipeline..."

        result = video_processor.process_video(
            job_id=job_id,
            input_video_path=video_path,
            output_dir=settings.outputs_dir / job_id,
            options=options,
            progress_cb=_update_progress,
        )

        with _jobs_lock:
            job = _jobs.get(job_id)
            if job:
                job.status = JobStatus.COMPLETED
                job.progress = 1.0
                job.message = (
                    f"Completed: {result['matches_found']} target match(es) across "
                    f"{result['unique_tracks_seen']} tracked person(s)."
                )
                job.duration_sec = result["duration_sec"]
                job.fps = result["fps"]
                job.total_frames = result["total_frames"]
                job.processed_frames = result["processed_frames"]
                job.unique_tracks_seen = result["unique_tracks_seen"]
                job.matches_found = result["matches_found"]
                job.annotated_video_url = result["annotated_video_url"]
                job.events = result["events"]
    except Exception as exc:
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job:
                job.status = JobStatus.FAILED
                job.progress = 1.0
                job.message = "Analysis failed"
                job.error = str(exc)


@app.post(f"{settings.api_prefix}/videos/analyze", response_model=AnalysisJob)
async def analyze_video(
    file: UploadFile = File(...),
    similarity_threshold: float = Form(settings.default_similarity_threshold),
    frame_stride: int = Form(settings.default_frame_stride),
    simulate_cctv_look: bool = Form(False),
    show_background_tracks: bool = Form(True),
    target_ids: Optional[str] = Form(None),
) -> AnalysisJob:
    if not watchlist_store.list_targets():
        raise HTTPException(
            status_code=400,
            detail="Please enroll at least one target person in the watchlist first.",
        )

    parsed_target_ids: Optional[list[str]] = None
    if target_ids:
        try:
            decoded = json.loads(target_ids)
            if isinstance(decoded, list) and decoded:
                parsed_target_ids = [str(x) for x in decoded]
        except json.JSONDecodeError:
            parsed_target_ids = [t.strip() for t in target_ids.split(",") if t.strip()]

    options = AnalysisOptions(
        similarity_threshold=similarity_threshold,
        frame_stride=frame_stride,
        simulate_cctv_look=simulate_cctv_look,
        show_background_tracks=show_background_tracks,
        target_ids=parsed_target_ids,
    )

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    upload_path = settings.uploads_dir / f"{job_id}{suffix}"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    upload_path.write_bytes(content)

    job = AnalysisJob(
        job_id=job_id,
        status=JobStatus.QUEUED,
        progress=0.0,
        message="Video uploaded. Queued for surveillance analysis...",
        video_filename=file.filename or "upload.mp4",
    )
    with _jobs_lock:
        _jobs[job_id] = job

    _executor.submit(_run_analysis_job, job_id, upload_path, options)
    return job


@app.get(f"{settings.api_prefix}/videos/jobs/{{job_id}}", response_model=AnalysisJob)
def get_job_status(job_id: str) -> AnalysisJob:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Analysis job not found.")
        return job


@app.get(f"{settings.api_prefix}/videos/jobs", response_model=list[AnalysisJob])
def list_jobs() -> list[AnalysisJob]:
    with _jobs_lock:
        return list(reversed(list(_jobs.values())))[:20]


@app.get(f"{settings.api_prefix}/samples")
def list_samples() -> list[dict]:
    """List optional preloaded sample clips placed in backend/samples/."""
    samples: list[dict] = []
    if settings.samples_dir.exists():
        for p in sorted(settings.samples_dir.glob("*.mp4")):
            samples.append(
                {
                    "filename": p.name,
                    "url": f"/media/samples/{p.name}",
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                }
            )
    return samples


# Serve built React SPA if present (production / Docker / Colab)
if settings.frontend_dist_dir.exists():
    assets_dir = settings.frontend_dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa_assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path.startswith("media/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = settings.frontend_dist_dir / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(settings.frontend_dist_dir / "index.html")
