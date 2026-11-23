"""EAR / MAR from MediaPipe face landmarks (478-point topology, pixel coordinates).

Shared by build_dataset.py (writes the `ear`, `mar` columns of data/index.csv) and anyone
tuning baseline thresholds, so everybody uses exactly the same definition.

EAR (Eye Aspect Ratio), per eye, six landmarks p1..p6:
    EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)       p1, p4 = eye corners
    reported value = mean of left and right eye
MAR (Mouth Aspect Ratio):
    MAR = |inner upper lip - inner lower lip| / |left mouth corner - right mouth corner|
          = |lm[13] - lm[14]| / |lm[78] - lm[308]|
    (same definition as scripts/label_spotcheck.py, so its thresholds carry over)

Landmarks must be in PIXELS (crop_face() returns them that way). Normalized 0-1 coordinates
would distort the ratios on non-square frames.
"""
import numpy as np

# p1..p6 = outer corner, upper-1, upper-2, inner corner, lower-2, lower-1
LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]
MOUTH_INNER_TOP, MOUTH_INNER_BOTTOM = 13, 14
MOUTH_CORNER_L, MOUTH_CORNER_R = 78, 308


def eye_aspect_ratio(lm, idx):
    p1, p2, p3, p4, p5, p6 = (np.asarray(lm[i], dtype=float) for i in idx)
    width = np.linalg.norm(p1 - p4)
    if width == 0:
        return float("nan")
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * width))


def ear(lm):
    """Mean EAR of both eyes."""
    return (eye_aspect_ratio(lm, LEFT_EYE_EAR) + eye_aspect_ratio(lm, RIGHT_EYE_EAR)) / 2


def mar(lm):
    width = np.linalg.norm(np.asarray(lm[MOUTH_CORNER_L], float) - np.asarray(lm[MOUTH_CORNER_R], float))
    if width == 0:
        return float("nan")
    gap = np.linalg.norm(np.asarray(lm[MOUTH_INNER_TOP], float) - np.asarray(lm[MOUTH_INNER_BOTTOM], float))
    return float(gap / width)
