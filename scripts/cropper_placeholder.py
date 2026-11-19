"""TEMPORARY stand-in for Person B's cropper, so Person A can test the pipeline end to end.

When B delivers, B puts the real function in scripts/cropper.py with the same signature:
    crop_face(frame_bgr) -> (eye_crops, mouth_crop, landmarks) or None
build_dataset.py uses scripts/cropper.py automatically if it exists, otherwise this file.

eye_crops is a list [left_eye, right_eye] (one eye per image -- same as MRL Eye, so datasets can mix).
Crops are square, CROP_SIZE x CROP_SIZE, BGR.

Needs the legacy MediaPipe "solutions" API:  pip install "mediapipe==0.10.21"
"""
import cv2
import numpy as np

from config import CROP_SIZE

# MediaPipe Face Mesh landmark indices (contours)
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]

EYE_SCALE = 1.8     # crop side = eye width * 1.8  (keeps brow + lid)
MOUTH_SCALE = 1.5   # crop side = mouth width/height * 1.5 (room for a wide-open yawn)

_mesh = None


def _get_mesh():
    global _mesh
    if _mesh is None:
        import mediapipe as mp
        _mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5)
    return _mesh


def _square_crop(img, pts, scale):
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * scale / 2
    l, t, r, b = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    h, w = img.shape[:2]
    pad = max(0, -l, -t, r - w, b - h)          # pad with black if crop runs off the frame
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        l, t, r, b = l + pad, t + pad, r + pad, b + pad
    crop = img[t:b, l:r]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def crop_face(frame_bgr):
    res = _get_mesh().process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    h, w = frame_bgr.shape[:2]
    lm = np.array([(p.x * w, p.y * h) for p in res.multi_face_landmarks[0].landmark])
    eyes = [_square_crop(frame_bgr, lm[LEFT_EYE], EYE_SCALE),
            _square_crop(frame_bgr, lm[RIGHT_EYE], EYE_SCALE)]
    mouth = _square_crop(frame_bgr, lm[MOUTH], MOUTH_SCALE)
    if any(c is None for c in eyes) or mouth is None:
        return None
    return eyes, mouth, lm
