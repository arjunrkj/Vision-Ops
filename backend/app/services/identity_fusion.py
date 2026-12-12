"""Temporal track-level identity fusion ("Sticky ID") and evidence timeline builder."""

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import uuid

import cv2
import numpy as np

from app.schemas import DetectionEvent


@dataclass
class TrackMatchDecision:
    target_id: str
    target_name: str
    similarity: float
    locked: bool


@dataclass
class _TargetCandidateStats:
    target_id: str
    target_name: str
    scores: list[float] = field(default_factory=list)
    hits_above_threshold: int = 0
    peak_similarity: float = 0.0
    best_crop_bgr: Optional[np.ndarray] = None
    first_time_sec: Optional[float] = None
    last_time_sec: float = 0.0
    total_track_frames: int = 0


class TrackIdentityManager:
    """Maintains per-track identity voting so targets stay labeled even when turning away."""

    def __init__(
        self,
        similarity_threshold: float = 0.36,
        min_confirm_hits: int = 2,
        high_confidence_lock_margin: float = 0.08,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.min_confirm_hits = min_confirm_hits
        self.high_confidence_lock_margin = high_confidence_lock_margin

        # track_id -> target_id -> stats
        self._track_candidates: dict[int, dict[str, _TargetCandidateStats]] = defaultdict(dict)
        # track_id -> locked target_id
        self._locked_identity: dict[int, str] = {}
        # track_id -> (first_seen, last_seen, frame_count)
        self._track_presence: dict[int, list[float]] = {}
        self._track_frame_counts: dict[int, int] = defaultdict(int)

    def record_track_presence(self, track_id: int, timestamp_sec: float) -> None:
        self._track_frame_counts[track_id] += 1
        if track_id not in self._track_presence:
            self._track_presence[track_id] = [timestamp_sec, timestamp_sec]
        else:
            self._track_presence[track_id][1] = max(
                self._track_presence[track_id][1], timestamp_sec
            )
        locked_tid = self._locked_identity.get(track_id)
        if locked_tid and locked_tid in self._track_candidates[track_id]:
            stats = self._track_candidates[track_id][locked_tid]
            stats.last_time_sec = max(stats.last_time_sec, timestamp_sec)
            stats.total_track_frames += 1

    def observe_face_match(
        self,
        track_id: int,
        target_id: str,
        target_name: str,
        similarity: float,
        timestamp_sec: float,
        crop_bgr: Optional[np.ndarray] = None,
    ) -> None:
        """Record a face similarity observation for a tracked person."""
        if similarity < self.similarity_threshold:
            return

        candidates = self._track_candidates[track_id]
        if target_id not in candidates:
            candidates[target_id] = _TargetCandidateStats(
                target_id=target_id,
                target_name=target_name,
                first_time_sec=timestamp_sec,
                last_time_sec=timestamp_sec,
            )

        stats = candidates[target_id]
        stats.scores.append(similarity)
        stats.hits_above_threshold += 1
        stats.last_time_sec = max(stats.last_time_sec, timestamp_sec)
        if stats.first_time_sec is None:
            stats.first_time_sec = timestamp_sec

        if similarity > stats.peak_similarity:
            stats.peak_similarity = similarity
            if crop_bgr is not None and crop_bgr.size > 0:
                stats.best_crop_bgr = crop_bgr.copy()

        # Lock identity if enough hits OR very high single-frame confidence
        if (
            stats.hits_above_threshold >= self.min_confirm_hits
            or similarity >= self.similarity_threshold + self.high_confidence_lock_margin
        ):
            current_locked = self._locked_identity.get(track_id)
            if current_locked is None:
                self._locked_identity[track_id] = target_id
            elif current_locked != target_id:
                current_peak = candidates[current_locked].peak_similarity
                if stats.peak_similarity > current_peak + 0.04:
                    self._locked_identity[track_id] = target_id

    def get_track_decision(self, track_id: int) -> Optional[TrackMatchDecision]:
        """Return confirmed (or leading tentative) identity for a track."""
        locked_tid = self._locked_identity.get(track_id)
        if locked_tid and locked_tid in self._track_candidates[track_id]:
            stats = self._track_candidates[track_id][locked_tid]
            avg_sim = float(np.mean(stats.scores)) if stats.scores else stats.peak_similarity
            return TrackMatchDecision(
                target_id=stats.target_id,
                target_name=stats.target_name,
                similarity=max(avg_sim, stats.peak_similarity * 0.95),
                locked=True,
            )
        return None

    @property
    def unique_tracks_count(self) -> int:
        return len(self._track_presence)

    def build_events(
        self,
        job_output_dir: Path,
        job_id: str,
        target_ref_thumbs: dict[str, str],
    ) -> list[DetectionEvent]:
        """Compile confirmed track identities into timeline DetectionEvents with evidence crops."""
        events: list[DetectionEvent] = []
        crops_dir = job_output_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        for track_id, target_id in self._locked_identity.items():
            stats = self._track_candidates[track_id].get(target_id)
            if stats is None:
                continue

            presence = self._track_presence.get(track_id, [stats.first_time_sec or 0.0, stats.last_time_sec])
            start_sec = float(presence[0])
            end_sec = float(max(presence[1], start_sec))

            crop_filename = f"ev_track_{track_id}_{target_id}.jpg"
            crop_path = crops_dir / crop_filename
            if stats.best_crop_bgr is not None and stats.best_crop_bgr.size > 0:
                cv2.imwrite(str(crop_path), stats.best_crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            else:
                blank = np.zeros((160, 120, 3), dtype=np.uint8)
                cv2.imwrite(str(crop_path), blank)

            avg_sim = float(np.mean(stats.scores)) if stats.scores else stats.peak_similarity
            events.append(
                DetectionEvent(
                    event_id=f"evt_{uuid.uuid4().hex[:8]}",
                    target_id=target_id,
                    target_name=stats.target_name,
                    track_id=track_id,
                    start_time_sec=round(start_sec, 2),
                    end_time_sec=round(end_sec, 2),
                    peak_similarity=round(float(stats.peak_similarity), 4),
                    avg_similarity=round(avg_sim, 4),
                    frame_count=int(self._track_frame_counts.get(track_id, len(stats.scores))),
                    evidence_crop_url=f"/media/outputs/{job_id}/crops/{crop_filename}",
                    reference_thumb_url=target_ref_thumbs.get(target_id, ""),
                )
            )

        events.sort(key=lambda e: e.start_time_sec)
        return events
