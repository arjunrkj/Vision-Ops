"""Configuration settings for VisionOps backend."""

import os
from pathlib import Path
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BASE_DIR.parent


class Settings(BaseModel):
    """Application runtime configuration."""

    app_name: str = "VisionOps Smart Surveillance"
    api_prefix: str = "/api"

    # Storage paths
    data_dir: Path = Path(os.getenv("VISIONOPS_DATA_DIR", str(BASE_DIR / "data")))
    watchlist_dir: Path = Path(os.getenv("VISIONOPS_WATCHLIST_DIR", str(BASE_DIR / "data" / "watchlist")))
    uploads_dir: Path = Path(os.getenv("VISIONOPS_UPLOADS_DIR", str(BASE_DIR / "data" / "uploads")))
    outputs_dir: Path = Path(os.getenv("VISIONOPS_OUTPUTS_DIR", str(BASE_DIR / "data" / "outputs")))
    samples_dir: Path = Path(os.getenv("VISIONOPS_SAMPLES_DIR", str(BASE_DIR / "samples")))
    models_dir: Path = Path(os.getenv("VISIONOPS_MODELS_DIR", str(BASE_DIR / "models")))
    frontend_dist_dir: Path = Path(os.getenv("VISIONOPS_FRONTEND_DIST_DIR", str(ROOT_DIR / "frontend" / "dist")))

    # Model settings
    yolo_model: str = os.getenv("VISIONOPS_YOLO_MODEL", "yolo11n.pt")
    insightface_model: str = os.getenv("VISIONOPS_INSIGHTFACE_MODEL", "buffalo_l")
    face_det_size: int = int(os.getenv("VISIONOPS_FACE_DET_SIZE", "640"))

    # Detection & tracking defaults
    default_similarity_threshold: float = float(os.getenv("VISIONOPS_SIMILARITY_THRESHOLD", "0.36"))
    high_confidence_lock_margin: float = 0.08
    min_confirm_hits: int = 2
    default_frame_stride: int = 2
    max_process_width: int = 1280
    person_conf_threshold: float = 0.35

    # Target classes (extensible for Phase 2 vehicles: [2, 3, 5, 7])
    person_class_id: int = 0
    vehicle_class_ids: tuple[int, ...] = (2, 3, 5, 7)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for path in (
            self.data_dir,
            self.watchlist_dir,
            self.uploads_dir,
            self.outputs_dir,
            self.samples_dir,
            self.models_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
