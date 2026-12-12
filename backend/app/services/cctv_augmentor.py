"""Synthetic CCTV domain adaptation and camera simulation utilities."""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class CCTVVariantSpec:
    name: str
    label: str
    description: str


PREVIEW_VARIANT_SPECS: tuple[CCTVVariantSpec, ...] = (
    CCTVVariantSpec(
        name="low_res",
        label="Low-Res (44px)",
        description="Simulates distant overhead camera downsampling & pixelation",
    ),
    CCTVVariantSpec(
        name="motion_blur",
        label="Motion Blur",
        description="Simulates walking subject blur at low shutter speed",
    ),
    CCTVVariantSpec(
        name="night_ir",
        label="Night IR / Low-Light",
        description="Simulates infrared monochrome sensor noise & contrast shift",
    ),
    CCTVVariantSpec(
        name="compressed",
        label="H.264 Stream",
        description="Simulates heavy DVR/RTSP bitrate compression artifacts",
    ),
)


def _degrade_low_res(image_bgr: np.ndarray, size: int = 44) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    scale_w = max(16, min(w, size))
    scale_h = max(16, int(round(scale_w * (h / max(w, 1)))))
    small = cv2.resize(image_bgr, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _degrade_motion_blur(image_bgr: np.ndarray, kernel_size: int = 7) -> np.ndarray:
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = np.ones(kernel_size, dtype=np.float32)
    kernel /= kernel_size
    return cv2.filter2D(image_bgr, -1, kernel)


def _degrade_night_ir(image_bgr: np.ndarray, seed: int = 42) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 10, enhanced.shape).astype(np.float32)
    noisy = np.clip(enhanced.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # Subtle cool/greenish CCTV IR tint
    b = np.clip(noisy.astype(np.float32) * 0.96, 0, 255).astype(np.uint8)
    g = np.clip(noisy.astype(np.float32) * 1.04, 0, 255).astype(np.uint8)
    r = np.clip(noisy.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
    return cv2.merge([b, g, r])


def _degrade_compressed(image_bgr: np.ndarray, quality: int = 18) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return image_bgr.copy()
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if decoded is None:
        return image_bgr.copy()
    # Slight contrast crush typical of DVR streams
    return cv2.convertScaleAbs(decoded, alpha=0.92, beta=-6)


def _degrade_overhead_tilt(image_bgr: np.ndarray) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    dx = w * 0.06
    dy = h * 0.05
    dst = np.float32([[dx, dy], [w - dx, dy], [0, h], [w, h]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        image_bgr, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101
    )


def _degrade_partial_shadow(image_bgr: np.ndarray) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    gradient = np.linspace(0.55, 1.05, w, dtype=np.float32)[None, :, None]
    shaded = np.clip(image_bgr.astype(np.float32) * gradient, 0, 255)
    return shaded.astype(np.uint8)


def generate_aligned_cctv_variants(aligned_face_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Generate degraded variants of an aligned 112x112 face crop for embedding bank."""
    return [
        ("original", aligned_face_bgr),
        ("low_res", _degrade_low_res(aligned_face_bgr, size=40)),
        ("motion_blur", _degrade_motion_blur(aligned_face_bgr, kernel_size=5)),
        ("night_ir", _degrade_night_ir(aligned_face_bgr)),
        ("compressed", _degrade_compressed(aligned_face_bgr, quality=20)),
        ("overhead_tilt", _degrade_overhead_tilt(aligned_face_bgr)),
        ("partial_shadow", _degrade_partial_shadow(aligned_face_bgr)),
    ]


def generate_cctv_preview_images(
    image_bgr: np.ndarray,
    face_bbox: list[float] | None = None,
    preview_size: int = 224,
) -> list[tuple[CCTVVariantSpec, np.ndarray]]:
    """Create square preview thumbnails illustrating how a target appears on CCTV."""
    h, w = image_bgr.shape[:2]
    if face_bbox is not None and len(face_bbox) == 4:
        x1, y1, x2, y2 = face_bbox
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        pad_x = bw * 0.35
        pad_y = bh * 0.35
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(w, int(x2 + pad_x))
        cy2 = min(h, int(y2 + pad_y))
        crop = image_bgr[cy1:cy2, cx1:cx2]
    else:
        side = min(h, w)
        cx1 = (w - side) // 2
        cy1 = (h - side) // 2
        crop = image_bgr[cy1 : cy1 + side, cx1 : cx1 + side]

    if crop.size == 0:
        crop = image_bgr

    square = cv2.resize(crop, (preview_size, preview_size), interpolation=cv2.INTER_AREA)

    degraders = {
        "low_res": lambda img: _degrade_low_res(img, size=44),
        "motion_blur": lambda img: _degrade_motion_blur(img, kernel_size=9),
        "night_ir": lambda img: _degrade_night_ir(img),
        "compressed": lambda img: _degrade_compressed(img, quality=16),
    }

    previews: list[tuple[CCTVVariantSpec, np.ndarray]] = []
    for spec in PREVIEW_VARIANT_SPECS:
        degraded = degraders[spec.name](square)
        previews.append((spec, degraded))
    return previews


def apply_cctv_camera_filter(
    frame_bgr: np.ndarray,
    frame_idx: int,
    fps: float,
    camera_label: str = "CAM-01 // MAIN ENTRANCE",
) -> np.ndarray:
    """Apply subtle simulated CCTV look & timestamp overlay to non-CCTV test clips."""
    # Desaturate 45% + slight contrast boost
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    blended = cv2.addWeighted(frame_bgr, 0.55, gray_bgr, 0.45, 0)
    blended = cv2.convertScaleAbs(blended, alpha=1.04, beta=-8)

    # Subtle scanlines every 4 rows
    blended[::4, :, :] = (blended[::4, :, :].astype(np.float32) * 0.92).astype(np.uint8)

    # Timestamp HUD
    seconds = frame_idx / max(fps, 1.0)
    mins = int(seconds // 60)
    secs = seconds % 60
    ts_text = f"{camera_label}   00:{mins:02d}:{secs:05.2f}   REC"
    h, w = blended.shape[:2]
    cv2.rectangle(blended, (14, 14), (min(w - 14, 520), 46), (10, 14, 20), -1)
    cv2.circle(blended, (30, 30), 5, (48, 68, 255), -1)
    cv2.putText(
        blended,
        ts_text,
        (44, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 235, 220),
        1,
        cv2.LINE_AA,
    )
    return blended
