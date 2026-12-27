import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

EYE_LANDMARK_IDS = [
    33, 133, 159, 145, 153, 158, 160, 144,
    362, 263, 386, 374, 380, 385, 387, 373,
    468, 469, 470, 471, 472,
    473, 474, 475, 476, 477,
]

DOT_COORDS = [
    (0.15, 0.15), (0.50, 0.15), (0.85, 0.15),
    (0.15, 0.50), (0.50, 0.50), (0.85, 0.50),
    (0.15, 0.85), (0.50, 0.85), (0.85, 0.85),
]

BASE_META_COLS = [
    "person_id", "label", "clip_id", "recorded_at",
    "session_condition", "frame_idx", "timestamp_ms", "face_detected",
]


def build_header() -> list[str]:
    cols = list(BASE_META_COLS)
    for idx in EYE_LANDMARK_IDS:
        cols.extend([f"lm_x_{idx}", f"lm_y_{idx}", f"lm_z_{idx}"])
    return cols


def create_landmarker(model_path: str) -> vision.FaceLandmarker:
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return vision.FaceLandmarker.create_from_options(options)


def draw_dot_screen(width: int, height: int, dot_idx: int, remaining_s: float, status: str) -> np.ndarray:
    canvas = np.full((height, width, 3), 28, dtype=np.uint8)
    nx, ny = DOT_COORDS[dot_idx]
    cx, cy = int(nx * width), int(ny * height)
    cv2.circle(canvas, (cx, cy), 22, (0, 220, 255), -1)
    cv2.circle(canvas, (cx, cy), 30, (255, 255, 255), 2)
    cv2.putText(canvas, f"Dot {dot_idx + 1}/9 | {remaining_s:.1f}s", (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 2)
    cv2.putText(canvas, f"{status} | ESC/Q = Emergency Stop", (30, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 220, 180), 2)
    return canvas


def append_rows(csv_path: Path, header: list[str], rows: list[list]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerows(rows)


def record_clip(cap, landmarker, csv_path, header, person_id, label, condition, duration_s, dot_idx=None, break_due=False) -> bool:
    clip_id = f"{person_id}_{label}_{condition}_{int(time.time() * 1000)}"
    recorded_at = datetime.now(timezone.utc).isoformat()
    start_t = time.perf_counter()
    frame_idx = 0
    rows = []
    win_name = "EyeMouse Recorder"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    last_ts = -1

    while True:
        elapsed = time.perf_counter() - start_t
        remaining = duration_s - elapsed
        if remaining <= 0:
            break
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(time.perf_counter() * 1000)
        if ts_ms <= last_ts:
            ts_ms = last_ts + 1
        last_ts = ts_ms
        result = landmarker.detect_for_video(mp_image, ts_ms)
        face_detected = 0
        lm_values = [np.nan] * (len(EYE_LANDMARK_IDS) * 3)
        if result.face_landmarks:
            face_detected = 1
            lms = result.face_landmarks[0]
            lm_values = []
            for idx in EYE_LANDMARK_IDS:
                pt = lms[idx]
                lm_values.extend([pt.x, pt.y, pt.z])
        rows.append([person_id, label, clip_id, recorded_at, condition, frame_idx, ts_ms, face_detected, *lm_values])
        frame_idx += 1
        if dot_idx is not None:
            view = draw_dot_screen(1280, 720, dot_idx, remaining, f"Recording {label}")
        else:
            view = frame.copy()
            cv2.putText(view, f"{person_id} | {label} | {remaining:.1f}s left", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            if break_due:
                cv2.putText(view, "10-MIN BREAK DUE! Rest eyes after clip.", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 180, 255), 2)
        cv2.imshow(win_name, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            append_rows(csv_path, header, rows)
            return False
    append_rows(csv_path, header, rows)
    print(f"[SAVED] clip_id={clip_id} frames={frame_idx}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--person-id", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--mode", choices=["dot_round", "normal_blink", "held_blink", "normal_work"], required=True)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--out", default="data_module/exports/landmarks.csv")
    args = parser.parse_args()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam not accessible.")
    header = build_header()
    out_path = Path(args.out)
    session_start = time.perf_counter()
    with create_landmarker(args.model) as landmarker:
        if args.mode == "dot_round":
            for dot_idx in range(9):
                break_due = (time.perf_counter() - session_start) >= 600
                if not record_clip(cap, landmarker, out_path, header, args.person_id, f"dot_{dot_idx + 1}", args.condition, args.duration, dot_idx=dot_idx, break_due=break_due):
                    break
        else:
            break_due = (time.perf_counter() - session_start) >= 600
            record_clip(cap, landmarker, out_path, header, args.person_id, args.mode, args.condition, args.duration, dot_idx=None, break_due=break_due)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()