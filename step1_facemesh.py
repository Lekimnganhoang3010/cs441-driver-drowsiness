import cv2
import mediapipe as mp
import time

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# 0 can be subtituted with a video file path, e.g. "video.mp4"
SOURCE = 0
cap = cv2.VideoCapture(SOURCE)

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,       
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
) as face_mesh:
    prev = time.time()
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe RGB
        result = face_mesh.process(rgb)

        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0]
            mp_drawing.draw_landmarks(
                frame, lm, mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style(),
            )
            status = "FACE: yes"
        else:
            status = "FACE: NOT FOUND"

        now = time.time()
        fps = 1 / (now - prev)
        prev = now
        cv2.putText(frame, f"{status}  FPS: {fps:.0f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Step 1 - Face Mesh (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()