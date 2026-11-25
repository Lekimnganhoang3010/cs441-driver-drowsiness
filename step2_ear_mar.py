import cv2
import mediapipe as mp
import numpy as np

#in the face mesh, the points used to calculate EAR and MAR are:
# order: p1(outer corner), p2, p3, p4(inner corner), p5, p6
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
# mouth: upper inner lip, lower inner lip, left corner, right corner
MOUTH = [13, 14, 78, 308]

EAR_THRESH = 0.20   # lower than this identified as close
MAR_THRESH = 0.50   # higher than this identified as yawning/mouth open

def to_px(lm, idx, w, h):
    return np.array([lm[idx].x * w, lm[idx].y * h])  # must convert to pixel coordinates

def dist(a, b):
    return np.linalg.norm(a - b)

def eye_ear(p):
    return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2.0 * dist(p[0], p[3]))

def mouth_mar(top, bottom, left, right):
    return dist(top, bottom) / dist(left, right)

mp_face_mesh = mp.solutions.face_mesh
cap = cv2.VideoCapture(0)
show_labels = False

with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                           min_detection_confidence=0.5,
                           min_tracking_confidence=0.5) as fm:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = fm.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark

            r = [to_px(lm, i, w, h) for i in RIGHT_EYE]
            l = [to_px(lm, i, w, h) for i in LEFT_EYE]
            m = [to_px(lm, i, w, h) for i in MOUTH]

            ear = (eye_ear(r) + eye_ear(l)) / 2.0
            mar = mouth_mar(m[0], m[1], m[2], m[3])

            # draw the points used, for visual verification
            for idx, pt in zip(RIGHT_EYE + LEFT_EYE + MOUTH, r + l + m):
                cv2.circle(frame, tuple(pt.astype(int)), 2, (0, 255, 0), -1)
                if show_labels:
                    cv2.putText(frame, str(idx), tuple(pt.astype(int) + 3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

            eyes = "CLOSED" if ear < EAR_THRESH else "open"
            mouth = "YAWN?" if mar > MAR_THRESH else "closed"
            cv2.putText(frame, f"EAR {ear:.2f} {eyes}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if eyes == "CLOSED" else (0, 255, 0), 2)
            cv2.putText(frame, f"MAR {mar:.2f} {mouth}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if mouth == "YAWN?" else (0, 255, 0), 2)
        else:
            cv2.putText(frame, "FACE NOT FOUND", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Step 2 - EAR/MAR (i: labels, q: quit)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("i"):
            show_labels = not show_labels

cap.release()
cv2.destroyAllWindows()