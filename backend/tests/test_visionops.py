"""Unit and integration tests for VisionOps core pipeline and API."""

from pathlib import Path
import sys
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas import AnalysisOptions  # noqa: E402
from app.services.cctv_augmentor import (  # noqa: E402
    apply_cctv_camera_filter,
    generate_aligned_cctv_variants,
    generate_cctv_preview_images,
)
from app.services.face_engine import DetectedFace  # noqa: E402
from app.services.identity_fusion import TrackIdentityManager  # noqa: E402
from app.services.tracker import TrackedObject  # noqa: E402
from app.services.video_pipeline import VideoProcessor  # noqa: E402
from app.services.watchlist import WatchlistStore, normalize_embedding  # noqa: E402


def _make_sample_image(w: int = 240, h: int = 240) -> np.ndarray:
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    cv2.circle(img, (w // 2, h // 2), 60, (90, 130, 170), -1)
    cv2.circle(img, (w // 2 - 20, h // 2 - 15), 8, (20, 20, 20), -1)
    cv2.circle(img, (w // 2 + 20, h // 2 - 15), 8, (20, 20, 20), -1)
    return img


def test_cctv_augmentor_variants_and_previews():
    aligned = _make_sample_image(112, 112)
    variants = generate_aligned_cctv_variants(aligned)
    assert len(variants) == 7
    names = [name for name, _ in variants]
    assert "original" in names
    assert "low_res" in names
    assert "night_ir" in names
    for _, img in variants:
        assert img.shape == (112, 112, 3)
        assert img.dtype == np.uint8

    previews = generate_cctv_preview_images(_make_sample_image(300, 300), [60, 60, 240, 240])
    assert len(previews) == 4
    for spec, img in previews:
        assert img.shape == (224, 224, 3)
        assert spec.label

    filtered = apply_cctv_camera_filter(_make_sample_image(640, 360), frame_idx=30, fps=30.0)
    assert filtered.shape == (360, 640, 3)


def test_watchlist_persistence_and_matching(tmp_path: Path):
    store = WatchlistStore(root_dir=tmp_path / "wl")
    base_vec = normalize_embedding(np.arange(512, dtype=np.float32) + 1.0)
    degraded_vec = normalize_embedding(base_vec + 0.05 * np.sin(np.arange(512, dtype=np.float32)))

    img = _make_sample_image(200, 200)
    target = store.create_person_target(
        name="Alex Mercer",
        notes="VIP demo",
        reference_images_bgr=[img],
        embeddings_list=[base_vec, degraded_vec],
        preview_items=[("low_res", "Low-Res", "desc", img)],
        face_quality_score=0.92,
    )
    assert target.embedding_count == 2

    # Reload from disk to verify persistence
    reloaded = WatchlistStore(root_dir=tmp_path / "wl")
    assert len(reloaded.list_targets()) == 1

    matched, score = reloaded.match_embedding(degraded_vec)
    assert matched is not None
    assert matched.id == target.id
    assert score > 0.95

    assert reloaded.delete_target(target.id) is True
    assert reloaded.list_targets() == []


def test_sticky_track_identity_fusion(tmp_path: Path):
    mgr = TrackIdentityManager(
        similarity_threshold=0.35, min_confirm_hits=2, high_confidence_lock_margin=0.10
    )
    crop = _make_sample_image(100, 120)

    # First low-margin hit should not lock yet
    mgr.record_track_presence(track_id=7, timestamp_sec=1.0)
    mgr.observe_face_match(7, "tgt_1", "Keanu", 0.39, 1.0, crop)
    assert mgr.get_track_decision(7) is None

    # Second hit locks the track
    mgr.record_track_presence(track_id=7, timestamp_sec=1.2)
    mgr.observe_face_match(7, "tgt_1", "Keanu", 0.41, 1.2, crop)
    decision = mgr.get_track_decision(7)
    assert decision is not None
    assert decision.locked is True
    assert decision.target_id == "tgt_1"

    # Turning away (no face match observed) keeps sticky identity intact
    mgr.record_track_presence(track_id=7, timestamp_sec=2.5)
    assert mgr.get_track_decision(7) is not None

    events = mgr.build_events(
        job_output_dir=tmp_path / "job1",
        job_id="job1",
        target_ref_thumbs={"tgt_1": "/media/watchlist/tgt_1/ref_0.jpg"},
    )
    assert len(events) == 1
    assert events[0].start_time_sec == 1.0
    assert events[0].end_time_sec == 2.5
    assert (tmp_path / "job1" / "crops" / "ev_track_7_tgt_1.jpg").exists()


def test_video_pipeline_end_to_end(tmp_path: Path):
    # Create a tiny synthetic 12-frame video
    video_path = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (320, 240)
    )
    for _ in range(12):
        writer.write(_make_sample_image(320, 240))
    writer.release()

    store = WatchlistStore(root_dir=tmp_path / "wl")
    target_vec = normalize_embedding(np.ones(512, dtype=np.float32))
    store.create_person_target(
        name="Demo Subject",
        notes="",
        reference_images_bgr=[_make_sample_image(128, 128)],
        embeddings_list=[target_vec],
        preview_items=[],
        face_quality_score=0.9,
    )

    class StubFaceEngine:
        def detect_face_in_person_box(self, frame_bgr, person_bbox):
            return DetectedFace(
                bbox=[100.0, 40.0, 180.0, 120.0],
                det_score=0.95,
                embedding=target_vec,
            )

    class StubTracker:
        def track_frame(self, frame_bgr, persist=True):
            return [
                TrackedObject(track_id=1, bbox=(80, 30, 220, 220), confidence=0.9, class_id=0),
                TrackedObject(track_id=2, bbox=(10, 40, 70, 210), confidence=0.7, class_id=0),
            ]

    # Force track 2 to not match by letting stub return face only for track 1 bbox
    class SelectiveFaceEngine:
        def detect_face_in_person_box(self, frame_bgr, person_bbox):
            if person_bbox[0] > 50:
                return DetectedFace(
                    bbox=[100.0, 40.0, 180.0, 120.0],
                    det_score=0.95,
                    embedding=target_vec,
                )
            return None

    processor = VideoProcessor(
        watchlist=store,
        face_engine=SelectiveFaceEngine(),  # type: ignore[arg-type]
        tracker_factory=lambda: StubTracker(),  # type: ignore[arg-type]
    )
    result = processor.process_video(
        job_id="job_test",
        input_video_path=video_path,
        output_dir=tmp_path / "out",
        options=AnalysisOptions(simulate_cctv_look=True, frame_stride=2),
    )
    assert result["total_frames"] == 12
    assert result["unique_tracks_seen"] == 2
    assert result["matches_found"] == 1
    assert (tmp_path / "out" / "annotated.mp4").exists()


def test_fastapi_watchlist_endpoints(tmp_path: Path, monkeypatch):
    from app import main as app_main

    temp_store = WatchlistStore(root_dir=tmp_path / "api_wl")
    monkeypatch.setattr(app_main, "watchlist_store", temp_store)

    target_vec = normalize_embedding(np.ones(512, dtype=np.float32))
    monkeypatch.setattr(
        app_main.face_engine,
        "extract_enrollment_embeddings",
        lambda imgs: ([target_vec], [20.0, 20.0, 140.0, 140.0], 0.91),
    )

    client = TestClient(app_main.app)
    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"

    ok, buf = cv2.imencode(".jpg", _make_sample_image(200, 200))
    assert ok
    res_enroll = client.post(
        "/api/watchlist/person",
        data={"name": "Test Celebrity", "notes": "Pitch sample"},
        files={"files": ("face.jpg", buf.tobytes(), "image/jpeg")},
    )
    assert res_enroll.status_code == 200
    created = res_enroll.json()
    assert created["name"] == "Test Celebrity"
    assert len(created["cctv_previews"]) == 4

    res_list = client.get("/api/watchlist")
    assert res_list.status_code == 200
    assert len(res_list.json()) == 1

    res_del = client.delete(f"/api/watchlist/{created['id']}")
    assert res_del.status_code == 200
    assert client.get("/api/watchlist").json() == []
