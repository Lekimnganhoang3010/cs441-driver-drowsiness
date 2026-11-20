"""Person B's cropper: MediaPipe FaceLandmarker (Tasks API) -> eye crops, mouth crop, landmarks.

    crop_face(frame_bgr) -> ([left_eye, right_eye], mouth, landmarks)  or None

- eye crops: one eye per image, [left side of image, right side of image]
- every crop is CROP_SIZE x CROP_SIZE, BGR uint8
- landmarks: (478, 2) float pixel array (x, y)
- returns None (never raises) when there is no usable face

Robustness steps (in order):
  1. detect on the raw frame
  2. no face -> retry on CLAHE-normalized frame (dark / IR / low-contrast)
  3. still none and frame is small -> retry on 2x upscaled frame (tiny faces)
  4. reject faces whose eye/mouth landmarks fall mostly outside the frame (partial face)

Needs mediapipe with the Tasks API and model/face_landmarker.task.
"""
from pathlib import Path

import cv2
import numpy as np

from config import CROP_SIZE, ROOT

MODEL_PATH = ROOT / "model" / "face_landmarker.task"

# FaceMesh landmark indices (same 478-point topology as the legacy API)
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]

EYE_SCALE = 1.8     # crop side = eye width * 1.8 (keeps brow + lid)
MOUTH_SCALE = 1.5   # crop side = mouth extent * 1.5 (room for a wide yawn)
MAX_OFFFRAME = 0.25     # reject if > 25% of a region's landmarks are off-frame
MIN_REGION_PX = 8       # reject if an eye/mouth region is smaller than this (px) -> unusable
SMALL_FRAME_SIDE = 480  # upscale-retry only when the short side is below this

_landmarker = None
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            output_face_blendshapes=False,
        )
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _landmarker


def _detect(img_bgr):
    """Return (478, 2) pixel landmarks in img_bgr's coordinates, or None."""
    import mediapipe as mp
    rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    res = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return None
    h, w = img_bgr.shape[:2]
    return np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)


def _normalize(img_bgr):
    """CLAHE on the luminance channel."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _find_landmarks(frame):
    lm = _detect(frame)
    if lm is not None:
        return lm
    lm = _detect(_normalize(frame))
    if lm is not None:
        return lm
    h, w = frame.shape[:2]
    if min(h, w) < SMALL_FRAME_SIDE:
        up = cv2.resize(frame, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        lm = _detect(_normalize(up))
        if lm is not None:
            return lm / 2.0
    return None


def _region_ok(pts, w, h):
    """True if the region is mostly in-frame and big enough to crop."""
    if not np.all(np.isfinite(pts)):
        return False
    off = ((pts[:, 0] < 0) | (pts[:, 0] >= w) | (pts[:, 1] < 0) | (pts[:, 1] >= h)).mean()
    if off > MAX_OFFFRAME:
        return False
    return max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) >= MIN_REGION_PX


def _square_crop(img, pts, scale):
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * scale / 2
    l, t, r, b = int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
    h, w = img.shape[:2]
    pad = max(0, -l, -t, r - w, b - h)          # black padding if crop runs off the frame
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        l, t, r, b = l + pad, t + pad, r + pad, b + pad
    crop = img[t:b, l:r]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE),
                      interpolation=cv2.INTER_AREA if crop.shape[0] >= CROP_SIZE else cv2.INTER_CUBIC)


def crop_face(frame_bgr):
    try:
        if frame_bgr is None or frame_bgr.ndim < 2 or frame_bgr.size == 0:
            return None
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        elif frame_bgr.shape[2] == 4:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)
        frame_bgr = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
        h, w = frame_bgr.shape[:2]

        lm = _find_landmarks(frame_bgr)
        if lm is None:
            return None
        regions = [lm[LEFT_EYE], lm[RIGHT_EYE], lm[MOUTH]]
        if not all(_region_ok(r, w, h) for r in regions):
            return None   # partial face / landmarks off-frame

        eyes = [_square_crop(frame_bgr, regions[0], EYE_SCALE),
                _square_crop(frame_bgr, regions[1], EYE_SCALE)]
        mouth = _square_crop(frame_bgr, regions[2], MOUTH_SCALE)
        if any(c is None for c in eyes) or mouth is None:
            return None
        return eyes, mouth, lm
    except Exception:
        return None
