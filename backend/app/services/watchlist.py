"""Watchlist persistence and fast cosine-similarity matching."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import threading
from typing import Optional
import uuid

import cv2
import numpy as np

from app.config import settings
from app.schemas import SimulatedVariantPreview, TargetType, WatchlistTarget


def normalize_embedding(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D embedding array."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, 1e-8)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


@dataclass
class TargetIndexEntry:
    target: WatchlistTarget
    embeddings: np.ndarray  # shape (K, D), normalized
    centroid: np.ndarray    # shape (D,), normalized


class WatchlistStore:
    """Thread-safe local watchlist store backed by JSON + NumPy `.npz` files."""

    def __init__(self, root_dir: Optional[Path] = None) -> None:
        self.root_dir = root_dir or settings.watchlist_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.root_dir / "targets.json"
        self._lock = threading.RLock()
        self._entries: dict[str, TargetIndexEntry] = {}
        self._load()

    def _load(self) -> None:
        if not self.metadata_path.exists():
            return
        try:
            raw = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except Exception:
            return
        for item in raw:
            target = WatchlistTarget.model_validate(item)
            emb_path = self.root_dir / target.id / "embeddings.npz"
            if emb_path.exists():
                data = np.load(emb_path)
                embeddings = normalize_embedding(data["embeddings"])
                centroid = normalize_embedding(data["centroid"])
            else:
                embeddings = np.zeros((0, 512), dtype=np.float32)
                centroid = np.zeros((512,), dtype=np.float32)
            self._entries[target.id] = TargetIndexEntry(
                target=target, embeddings=embeddings, centroid=centroid
            )

    def _save_metadata(self) -> None:
        payload = [entry.target.model_dump(mode="json") for entry in self._entries.values()]
        self.metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_targets(self) -> list[WatchlistTarget]:
        with self._lock:
            return [entry.target for entry in self._entries.values()]

    def get_target(self, target_id: str) -> Optional[WatchlistTarget]:
        with self._lock:
            entry = self._entries.get(target_id)
            return entry.target if entry else None

    def delete_target(self, target_id: str) -> bool:
        with self._lock:
            if target_id not in self._entries:
                return False
            del self._entries[target_id]
            target_dir = self.root_dir / target_id
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)
            self._save_metadata()
            return True

    def create_person_target(
        self,
        name: str,
        notes: str,
        reference_images_bgr: list[np.ndarray],
        embeddings_list: list[np.ndarray],
        preview_items: list[tuple[str, str, str, np.ndarray]],
        face_quality_score: float,
    ) -> WatchlistTarget:
        """Persist a new enrolled person target, reference images, previews, and embeddings."""
        if not embeddings_list:
            raise ValueError("At least one valid face embedding is required to enroll a person.")

        target_id = f"tgt_{uuid.uuid4().hex[:10]}"
        target_dir = self.root_dir / target_id
        target_dir.mkdir(parents=True, exist_ok=True)

        ref_urls: list[str] = []
        for idx, img in enumerate(reference_images_bgr):
            filename = f"ref_{idx}.jpg"
            cv2.imwrite(str(target_dir / filename), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            ref_urls.append(f"/media/watchlist/{target_id}/{filename}")

        previews: list[SimulatedVariantPreview] = []
        for variant_name, label, description, preview_img in preview_items:
            filename = f"sim_{variant_name}.png"
            cv2.imwrite(str(target_dir / filename), preview_img)
            previews.append(
                SimulatedVariantPreview(
                    variant_name=variant_name,
                    label=label,
                    description=description,
                    image_url=f"/media/watchlist/{target_id}/{filename}",
                )
            )

        emb_matrix = normalize_embedding(np.vstack(embeddings_list))
        centroid = normalize_embedding(np.mean(emb_matrix, axis=0))
        np.savez(target_dir / "embeddings.npz", embeddings=emb_matrix, centroid=centroid)

        target = WatchlistTarget(
            id=target_id,
            name=name.strip(),
            target_type=TargetType.PERSON,
            notes=notes.strip(),
            reference_image_urls=ref_urls,
            cctv_previews=previews,
            embedding_count=int(emb_matrix.shape[0]),
            face_quality_score=round(float(face_quality_score), 3),
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        with self._lock:
            self._entries[target_id] = TargetIndexEntry(
                target=target, embeddings=emb_matrix, centroid=centroid
            )
            self._save_metadata()
        return target

    def match_embedding(
        self,
        query_embedding: np.ndarray,
        target_ids: Optional[list[str]] = None,
    ) -> tuple[Optional[WatchlistTarget], float]:
        """Return best matching WatchlistTarget and similarity score in [-1, 1]."""
        q = normalize_embedding(query_embedding)
        best_target: Optional[WatchlistTarget] = None
        best_score = -1.0

        with self._lock:
            candidates = (
                [self._entries[tid] for tid in target_ids if tid in self._entries]
                if target_ids
                else list(self._entries.values())
            )
            for entry in candidates:
                if entry.embeddings.shape[0] == 0:
                    continue
                centroid_sim = float(np.dot(entry.centroid, q))
                gallery_sims = entry.embeddings @ q
                max_gallery_sim = float(np.max(gallery_sims))
                # Blend centroid stability with degraded gallery peak match
                score = max(centroid_sim, 0.97 * max_gallery_sim)
                if score > best_score:
                    best_score = score
                    best_target = entry.target

        return best_target, best_score
