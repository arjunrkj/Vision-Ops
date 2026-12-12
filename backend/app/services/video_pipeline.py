"""End-to-end CCTV video processing, annotation, and H.264 transcoding pipeline."""

from collections import defaultdict, deque
from pathlib import Path
import shutil
import subprocess
from typing import Callable, Optional

import cv2
import numpy as np

from app.config import settings
from app.schemas import AnalysisOptions, DetectionEvent
from app.services.cctv_augmentor import apply_cctv_camera_filter
from app.services.face_engine import FaceEngine
from app.services.identity_fusion import TrackIdentityManager, TrackMatchDecision
from app.services.tracker import PersonTracker, TrackedObject
from app.services.watchlist import WatchlistStore


# Distinct high-contrast BGR colors for different watchlist targets
TARGET_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (129, 185, 16),   # Emerald (#10B981)
    (36, 158, 245),   # Amber (#F59E24)
    (246, 130, 59),   # Blue (#3B82F6)
    (153, 72, 236),   # Pink/Rose
    (212, 182, 6),    # Cyan
)


def _find_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def transcode_to_h264(input_path: Path, output_path: Path) -> bool:
    """Convert raw OpenCV video to browser-compatible H.264 MP4 with faststart."""
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe:
        return False

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0


def _draw_corner_box(
    img: np.ndarray,
    bbox: tuple[int, int, int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    corner_len: int = 18,
) -> None:
    x1, y1, x2, y2 = bbox
    cl = min(corner_len, max(6, (x2 - x1) // 4), max(6, (y2 - y1) // 4))
    # Faint full rectangle
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    # Crisp corner brackets
    cv2.line(img, (x1, y1), (x1 + cl, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + cl), color, thickness)
    cv2.line(img, (x2, y1), (x2 - cl, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + cl), color, thickness)
    cv2.line(img, (x1, y2), (x1 + cl, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - cl), color, thickness)
    cv2.line(img, (x2, y2), (x2 - cl, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - cl), color, thickness)


def _crop_padded_evidence(
    frame_bgr: np.ndarray, bbox: list[float] | tuple[int, int, int, int]
) -> np.ndarray:
    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx1 = max(0, int(x1 - bw * 0.35))
    cy1 = max(0, int(y1 - bh * 0.35))
    cx2 = min(fw, int(x2 + bw * 0.35))
    cy2 = min(fh, int(y2 + bh * 0.35))
    return frame_bgr[cy1:cy2, cx1:cx2]


class VideoProcessor:
    """Processes uploaded CCTV videos against enrolled watchlist targets."""

    def __init__(
        self,
        watchlist: WatchlistStore,
        face_engine: FaceEngine,
        tracker_factory: Optional[Callable[[], PersonTracker]] = None,
    ) -> None:
        self.watchlist = watchlist
        self.face_engine = face_engine
        self.tracker_factory = tracker_factory or (lambda: PersonTracker())

    def process_video(
        self,
        job_id: str,
        input_video_path: Path,
        output_dir: Path,
        options: AnalysisOptions,
        progress_cb: Optional[Callable[[float, str, int, int], None]] = None,
    ) -> dict:
        output_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(input_video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {input_video_path.name}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        scale = 1.0
        if orig_w > settings.max_process_width:
            scale = settings.max_process_width / float(orig_w)
        out_w = max(2, int(orig_w * scale) - (int(orig_w * scale) % 2))
        out_h = max(2, int(orig_h * scale) - (int(orig_h * scale) % 2))

        raw_out_path = output_dir / "annotated_raw.mp4"
        final_out_path = output_dir / "annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_out_path), fourcc, fps, (out_w, out_h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Failed to initialize OpenCV VideoWriter.")

        tracker = self.tracker_factory()
        identity_mgr = TrackIdentityManager(
            similarity_threshold=options.similarity_threshold,
            min_confirm_hits=settings.min_confirm_hits,
            high_confidence_lock_margin=settings.high_confidence_lock_margin,
        )

        target_color_map: dict[str, tuple[int, int, int]] = {}
        target_ref_thumbs: dict[str, str] = {}
        for idx, tgt in enumerate(self.watchlist.list_targets()):
            target_color_map[tgt.id] = TARGET_PALETTE_BGR[idx % len(TARGET_PALETTE_BGR)]
            if tgt.reference_image_urls:
                target_ref_thumbs[tgt.id] = tgt.reference_image_urls[0]

        trails: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=28))
        last_tracks: list[TrackedObject] = []
        last_face_boxes: dict[int, list[float]] = {}
        frame_idx = 0
        processed_count = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame.shape[1] != out_w or frame.shape[0] != out_h:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                timestamp_sec = frame_idx / fps

                if frame_idx % options.frame_stride == 0:
                    tracks = tracker.track_frame(frame, persist=True)
                    last_tracks = tracks
                    processed_count += 1

                    for trk in tracks:
                        identity_mgr.record_track_presence(trk.track_id, timestamp_sec)
                        decision = identity_mgr.get_track_decision(trk.track_id)

                        # Match faces on unlocked tracks, or periodically refine locked evidence crop
                        should_check_face = (decision is None) or (
                            processed_count % 6 == 0
                        )
                        if should_check_face:
                            face = self.face_engine.detect_face_in_person_box(frame, trk.bbox)
                            if face is not None:
                                last_face_boxes[trk.track_id] = face.bbox
                                matched_target, sim = self.watchlist.match_embedding(
                                    face.embedding, target_ids=options.target_ids
                                )
                                if matched_target is not None:
                                    crop = _crop_padded_evidence(frame, face.bbox)
                                    identity_mgr.observe_face_match(
                                        track_id=trk.track_id,
                                        target_id=matched_target.id,
                                        target_name=matched_target.name,
                                        similarity=sim,
                                        timestamp_sec=timestamp_sec,
                                        crop_bgr=crop,
                                    )
                else:
                    tracks = last_tracks
                    for trk in tracks:
                        identity_mgr.record_track_presence(trk.track_id, timestamp_sec)

                display_frame = (
                    apply_cctv_camera_filter(frame, frame_idx, fps)
                    if options.simulate_cctv_look
                    else frame.copy()
                )

                for trk in tracks:
                    x1, y1, x2, y2 = trk.bbox
                    x1 = max(0, min(out_w - 1, x1))
                    y1 = max(0, min(out_h - 1, y1))
                    x2 = max(x1 + 1, min(out_w, x2))
                    y2 = max(y1 + 1, min(out_h, y2))

                    decision: Optional[TrackMatchDecision] = identity_mgr.get_track_decision(
                        trk.track_id
                    )
                    if decision is not None:
                        color = target_color_map.get(decision.target_id, TARGET_PALETTE_BGR[0])
                        _draw_corner_box(display_frame, (x1, y1, x2, y2), color, thickness=3)

                        # Update & draw footpoint trajectory trail
                        foot = ((x1 + x2) // 2, y2)
                        trails[trk.track_id].append(foot)
                        pts = list(trails[trk.track_id])
                        for i in range(1, len(pts)):
                            cv2.line(display_frame, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)

                        # Draw face indicator if recently seen
                        if trk.track_id in last_face_boxes:
                            fx1, fy1, fx2, fy2 = [int(v) for v in last_face_boxes[trk.track_id]]
                            cv2.rectangle(display_frame, (fx1, fy1), (fx2, fy2), color, 1)

                        # Pill badge
                        pct = int(round(min(0.99, max(0.0, decision.similarity)) * 100))
                        label = f"{decision.target_name.upper()}  {pct}%  #{trk.track_id}"
                        (tw, th), _ = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2
                        )
                        ly1 = max(0, y1 - th - 14)
                        cv2.rectangle(
                            display_frame,
                            (x1, ly1),
                            (min(out_w, x1 + tw + 14), ly1 + th + 12),
                            color,
                            -1,
                        )
                        cv2.putText(
                            display_frame,
                            label,
                            (x1 + 7, ly1 + th + 5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.56,
                            (12, 16, 22),
                            2,
                            cv2.LINE_AA,
                        )
                    elif options.show_background_tracks:
                        muted = (110, 125, 140)
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), muted, 1)
                        cv2.putText(
                            display_frame,
                            f"PERSON #{trk.track_id}",
                            (x1 + 4, max(14, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.42,
                            muted,
                            1,
                            cv2.LINE_AA,
                        )

                writer.write(display_frame)
                frame_idx += 1

                if progress_cb and (frame_idx % 10 == 0 or frame_idx == total_frames):
                    pct = min(0.90, frame_idx / max(total_frames, 1) * 0.90)
                    progress_cb(
                        pct,
                        f"Analyzing frame {frame_idx}/{max(total_frames, frame_idx)}...",
                        frame_idx,
                        identity_mgr.unique_tracks_count,
                    )
        finally:
            cap.release()
            writer.release()

        if progress_cb:
            progress_cb(
                0.93,
                "Encoding browser-ready H.264 surveillance stream...",
                frame_idx,
                identity_mgr.unique_tracks_count,
            )

        transcoded = transcode_to_h264(raw_out_path, final_out_path)
        if transcoded:
            raw_out_path.unlink(missing_ok=True)
        else:
            raw_out_path.rename(final_out_path)

        events: list[DetectionEvent] = identity_mgr.build_events(
            job_output_dir=output_dir,
            job_id=job_id,
            target_ref_thumbs=target_ref_thumbs,
        )

        duration_sec = round(frame_idx / fps, 2) if fps > 0 else 0.0
        return {
            "duration_sec": duration_sec,
            "fps": round(fps, 2),
            "total_frames": frame_idx,
            "processed_frames": processed_count,
            "unique_tracks_seen": identity_mgr.unique_tracks_count,
            "matches_found": len(events),
            "annotated_video_url": f"/media/outputs/{job_id}/annotated.mp4",
            "events": events,
        }
