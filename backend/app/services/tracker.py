"""Unified person (and extensible vehicle) detector + ByteTrack multi-object tracker."""

from dataclasses import dataclass
import threading
from typing import Optional

import numpy as np

from app.config import settings


@dataclass
class TrackedObject:
    track_id: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) pixel coords
    confidence: float
    class_id: int


class PersonTracker:
    """YOLO11 + ByteTrack wrapper.

    A fresh model instance per video job guarantees clean isolated tracker state
    while sharing downloaded weights on disk.
    """

    def __init__(self, classes: Optional[list[int]] = None) -> None:
        self._classes = classes or [settings.person_class_id]
        self._lock = threading.Lock()
        self._model = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from ultralytics import YOLO

            model_path = settings.models_dir / settings.yolo_model
            source = str(model_path) if model_path.exists() else settings.yolo_model
            self._model = YOLO(source)

    def warm_up(self) -> None:
        self._ensure_loaded()

    def track_frame(
        self, frame_bgr: np.ndarray, persist: bool = True
    ) -> list[TrackedObject]:
        """Run detection + ByteTrack on a single BGR frame."""
        self._ensure_loaded()
        results = self._model.track(
            frame_bgr,
            persist=persist,
            classes=self._classes,
            tracker="bytetrack.yaml",
            conf=settings.person_conf_threshold,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()
        ids = (
            boxes.id.int().cpu().numpy()
            if boxes.id is not None
            else np.arange(1, len(xyxy) + 1)
        )

        tracked: list[TrackedObject] = []
        for box, tid, conf, cls_id in zip(xyxy, ids, confs, clss):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            tracked.append(
                TrackedObject(
                    track_id=int(tid),
                    bbox=(x1, y1, x2, y2),
                    confidence=float(conf),
                    class_id=int(cls_id),
                )
            )
        return tracked
