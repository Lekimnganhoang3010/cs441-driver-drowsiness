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
