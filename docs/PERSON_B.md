# Person B — MediaPipe cropper & label cleaning

## What you need to know first

- **A placeholder cropper already exists:** `scripts/cropper_placeholder.py`. It works on D3S
  (100% face detection on 1,319 frames). Start from it — copy it to **`scripts/cropper.py`** and improve.
  `build_dataset.py` uses `cropper.py` automatically when it exists.
- **Keep the exact signature** (A's builder depends on it):
  ```python
  def crop_face(frame_bgr) -> tuple[list[np.ndarray], np.ndarray, np.ndarray] | None:
      # returns ([left_eye, right_eye], mouth, landmarks)   or None if no usable face
  ```
  - eye crops: **one eye per image**, `[left side of image, right side of image]` (A saves them as `_L` / `_R`)
  - every crop **224 × 224, BGR uint8**
  - `landmarks`: the (468/478, 2) pixel array — C can reuse it for EAR/MAR
  - **return `None`, never raise**, on failure: A's builder logs it to `stats/crop_failures.csv`
- Placeholder settings you can tune: eye crop side = eye width × 1.8, mouth = 1.5, square, black padding at
  frame edges. Landmark index lists are at the top of the file.
- MediaPipe is pinned to `0.10.21` in `requirements.txt` because the placeholder uses the legacy
  `mp.solutions.face_mesh` API. If you switch to the newer Tasks API, update `requirements.txt` too.

## Action plan

1. **Cropper** (`scripts/cropper.py`)
   - [ ] Handle: no face, partial face (landmarks off-frame), glasses glare, very small faces
   - [ ] Optional: CLAHE / brightness normalization before detection for dark or IR frames
   - [ ] Tell A when it's pushed → A rebuilds with `--overwrite`
2. **Detection rate per source**
   - [ ] D3S: rerun after your changes (`stats/stats.md` → "Face detection rate" table is generated for you)
   - [ ] IR / glasses / dark: needs NTHU-DDD (or YawDD/MRL) — report when available. D3S has none of these.
3. **Label spot-check** (D3S labels are frame-level, so no MAR pre-filter is needed — but check them)
   - [ ] Sample ~100 crops per class from `data/index.csv` and look at them; report the error rate
   - [ ] **Known suspects:**
     - `d3s_sub3` **open** eyes: she often looks down, many "open" crops look half-closed
     - **yawn** frames at the start/end of each yawn: mouth only slightly open
     - **Happy** (smiling) frames labeled `no_yawn`: fine, but check none show an open mouth
   - [ ] Apply the fixes yourself (relabel or drop the bad frames, e.g. in `frames/manifest.csv`), push,
         then tell A, who rebuilds the crops and stats
4. **For NTHU-DDD later** (video-level labels): use MAR to keep only frames where the mouth is actually open
   in yawning clips, then spot-check 100 frames; same idea for eye labels if only video-level.

## Deliverables

`crop_face()` in `scripts/cropper.py` · per-source detection-rate table · spot-check error rate + cleaned labels
