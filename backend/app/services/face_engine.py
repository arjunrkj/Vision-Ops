"""Face detection, alignment, and CCTV-augmented embedding extraction."""

from dataclasses import dataclass
import threading
from typing import Optional

import cv2
import numpy as np

from app.config import settings
from app.services.cctv_augmentor import generate_aligned_cctv_variants
from app.services.watchlist import normalize_embedding


@dataclass
class DetectedFace:
    bbox: list[float]  # [x1, y1, x2, y2] in source image coordinates
    det_score: float
    embedding: np.ndarray  # normalized 512-d vector
    aligned_crop: Optional[np.ndarray] = None


class FaceEngine:
    """Lazy-loading InsightFace wrapper with CCTV-domain enrollment augmentation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._app = None
        self._rec_model = None
        self._face_align = None
        self.device_label = self._detect_device_label()

    @staticmethod
    def _detect_device_label() -> str:
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            if "CUDAExecutionProvider" in providers:
                return "CUDA (GPU)"
        except Exception:
            pass
        return "CPU"

    @property
    def is_ready(self) -> bool:
        return self._app is not None

    def _ensure_loaded(self) -> None:
        if self._app is not None:
            return
        with self._lock:
            if self._app is not None:
                return
            import onnxruntime as ort
            from insightface.app import FaceAnalysis
            from insightface.utils import face_align

            available = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )
            app = FaceAnalysis(
                name=settings.insightface_model,
                root=str(settings.models_dir),
                providers=providers,
            )
            ctx_id = 0 if "CUDAExecutionProvider" in available else -1
            app.prepare(
                ctx_id=ctx_id,
                det_size=(settings.face_det_size, settings.face_det_size),
                det_thresh=0.45,
            )
            self._app = app
            self._rec_model = app.models.get("recognition")
            self._face_align = face_align

    def embed_aligned_crop(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """Compute L2-normalized embedding from an aligned 112x112 BGR face crop."""
        self._ensure_loaded()
        if self._rec_model is None:
            raise RuntimeError("InsightFace recognition model was not loaded.")
        feat = self._rec_model.get_feat(aligned_bgr)
        return normalize_embedding(np.asarray(feat).reshape(-1))

    def detect_primary_face(
        self, image_bgr: np.ndarray, include_aligned: bool = True
    ) -> Optional[DetectedFace]:
        """Detect the most prominent face in an image."""
        self._ensure_loaded()
        faces = self._app.get(image_bgr)
        if not faces:
            return None

        # Prefer largest area weighted by detection confidence
        best = max(
            faces,
            key=lambda f: max(1.0, (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            * float(getattr(f, "det_score", 0.5)),
        )
        aligned = None
        if include_aligned and getattr(best, "kps", None) is not None and self._face_align is not None:
            aligned = self._face_align.norm_crop(image_bgr, landmark=best.kps, image_size=112)

        emb = normalize_embedding(np.asarray(best.normed_embedding, dtype=np.float32))
        return DetectedFace(
            bbox=[float(v) for v in best.bbox],
            det_score=float(getattr(best, "det_score", 0.0)),
            embedding=emb,
            aligned_crop=aligned,
        )

    def extract_enrollment_embeddings(
        self, reference_images_bgr: list[np.ndarray]
    ) -> tuple[list[np.ndarray], Optional[list[float]], float]:
        """Extract clean + CCTV-simulated embeddings from uploaded person photos.

        Returns:
            (embeddings_list, primary_face_bbox_on_first_image, avg_quality_score)
        """
        embeddings: list[np.ndarray] = []
        primary_bbox: Optional[list[float]] = None
        quality_scores: list[float] = []

        for idx, img in enumerate(reference_images_bgr):
            face = self.detect_primary_face(img, include_aligned=True)
            if face is None:
                continue
            if idx == 0 or primary_bbox is None:
                primary_bbox = face.bbox
            quality_scores.append(face.det_score)
            embeddings.append(face.embedding)

            # Augment the aligned 112x112 face crop into CCTV-degraded variants
            if face.aligned_crop is not None:
                variants = generate_aligned_cctv_variants(face.aligned_crop)
                for variant_name, variant_crop in variants:
                    if variant_name == "original":
                        continue
                    try:
                        var_emb = self.embed_aligned_crop(variant_crop)
                        embeddings.append(var_emb)
                    except Exception:
                        continue

        avg_quality = float(np.mean(quality_scores)) if quality_scores else 0.0
        return embeddings, primary_bbox, avg_quality

    def detect_face_in_person_box(
        self,
        frame_bgr: np.ndarray,
        person_bbox: tuple[int, int, int, int],
    ) -> Optional[DetectedFace]:
        """Search the upper body region of a tracked person for a face, upscaling small crops."""
        fh, fw = frame_bgr.shape[:2]
        x1, y1, x2, y2 = person_bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        # Upper 62% of person bounding box with slight horizontal padding
        pad_x = int(bw * 0.12)
        pad_top = int(bh * 0.08)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_top)
        cx2 = min(fw, x2 + pad_x)
        cy2 = min(fh, y1 + int(bh * 0.62))

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return None

        # Upscale small distant CCTV crops so SCRFD resolves tiny faces reliably
        scale = 1.0
        if crop.shape[1] < 240:
            scale = 240.0 / crop.shape[1]
            scale = min(scale, 3.0)
            crop_proc = cv2.resize(
                crop,
                (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            crop_proc = crop

        face = self.detect_primary_face(crop_proc, include_aligned=False)
        if face is None:
            return None

        # Map face bbox back to full frame coordinates
        fx1, fy1, fx2, fy2 = face.bbox
        mapped_bbox = [
            cx1 + fx1 / scale,
            cy1 + fy1 / scale,
            cx1 + fx2 / scale,
            cy1 + fy2 / scale,
        ]
        return DetectedFace(
            bbox=mapped_bbox,
            det_score=face.det_score,
            embedding=face.embedding,
        )
