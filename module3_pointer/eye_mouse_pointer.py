# AI assisted, Claude, 31 Dec 2026
import argparse
import time
from collections import deque
import cv2
import numpy as np
import pandas as pd
import pyautogui
import winsound
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.ensemble import RandomForestRegressor
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--hold", type=float, default=0.7)
parser.add_argument("--nomove", action="store_true")
parser.add_argument("--data", default="data_module/exports/features_pointer_final.csv")
args = parser.parse_args()
DOT_COORDS = [(0.15, 0.15), (0.50, 0.15), (0.85, 0.15), (0.15, 0.50), (0.50, 0.50), (0.85, 0.50), (0.15, 0.85), (0.50, 0.85), (0.85, 0.85)]
columns = ["right_iris_h", "right_iris_v", "right_openness", "left_iris_h", "left_iris_v", "left_openness", "eye_x", "eye_y", "eye_dist", "tilt", "turn"]
screen_width_cm = 29.44
screen_height_cm = 16.56
screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = False
base = pd.read_csv(args.data)
base_x = base[columns].values
base_y = np.array([DOT_COORDS[int(name.split("_")[1]) - 1] for name in base["label"]])
user_rows = []
def get_features(landmarks):
    def p(i):
        return np.array([landmarks[i].x, landmarks[i].y, landmarks[i].z])
    values = []
    for a, b, top, bottom, iris in [(33, 133, 159, 145, 468), (362, 263, 386, 374, 473)]:
        pa, pb, pt, pbt, pi = p(a), p(b), p(top), p(bottom), p(iris)
        width = np.linalg.norm(pb[:2] - pa[:2])
        middle_y = (pa[1] + pb[1]) / 2
        values += [(pi[0] - pa[0]) / (pb[0] - pa[0]), (pi[1] - middle_y) / width, np.linalg.norm(pbt[:2] - pt[:2]) / width]
    left, right = p(33), p(263)
    dx = right[0] - left[0]
    dy = right[1] - left[1]
    eye_dist = np.hypot(dx, dy)
    values += [(left[0] + right[0]) / 2, (left[1] + right[1]) / 2, eye_dist, np.arctan2(dy, dx), (right[2] - left[2]) / eye_dist]
    return np.array(values)
def train():
    x = base_x
    y = base_y
    weights = np.ones(len(base_x))
    if len(user_rows) > 0:
        x = np.vstack([base_x, np.array([row[0] for row in user_rows])])
        y = np.vstack([base_y, np.array([row[1] for row in user_rows])])
        weights = np.concatenate([weights, np.full(len(user_rows), 20.0)])
    model_x = RandomForestRegressor(n_estimators=50, random_state=0).fit(x, y[:, 0], sample_weight=weights)
    model_y = RandomForestRegressor(n_estimators=50, random_state=0).fit(x, y[:, 1], sample_weight=weights)
    return model_x, model_y
def predict(models, relative):
    fx = float(np.clip(models[0].predict([relative])[0], 0, 1))
    fy = float(np.clip(models[1].predict([relative])[0], 0, 1))
    return fx, fy
def read_features(cap, landmarker):
    ok, frame = cap.read()
    if not ok:
        return None, None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, int(time.time() * 1000))
    if len(result.face_landmarks) == 0:
        return frame, None
    return frame, get_features(result.face_landmarks[0])
def record_round(cap, landmarker, message):
    clips = []
    all_features = []
    for number in range(9):
        canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
        cv2.putText(canvas, message + " - get ready", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        cv2.circle(canvas, (int(DOT_COORDS[number][0] * screen_w), int(DOT_COORDS[number][1] * screen_h)), 20, (0, 0, 255), -1)
        cv2.namedWindow("dots", cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty("dots", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow("dots", canvas)
        start = time.time()
        collected = []
        while time.time() - start < 2.0:
            frame, features = read_features(cap, landmarker)
            cv2.waitKey(1)
            if features is not None and time.time() - start > 0.5:
                collected.append(features)
        if len(collected) < 10:
            cv2.destroyWindow("dots")
            print("Face not seen well at dot", number + 1, "- try again")
            return None, None
        clips.append((np.median(collected, axis=0), DOT_COORDS[number][0], DOT_COORDS[number][1]))
        all_features += collected
    cv2.destroyWindow("dots")
    return clips, np.array(all_features)
def round_error_cm(models, clips, usual):
    errors = []
    for features, true_x, true_y in clips:
        fx, fy = predict(models, features - usual)
        errors.append(np.sqrt(((true_x - fx) * screen_width_cm) ** 2 + ((true_y - fy) * screen_height_cm) ** 2))
    return float(np.mean(errors))
def eyes_closed(features):
    return (features[2] + features[5]) / 2 < closed_limit
def play_click_sound():
    winsound.Beep(1000, 120)
base_options = mp_python.BaseOptions(model_asset_path=args.model)
options = vision.FaceLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO, num_faces=1)
landmarker = vision.FaceLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)
print("Setup: look at each red dot for 2 seconds (about 20 seconds).")
clips = None
while clips is None:
    clips, setup_features = record_round(cap, landmarker, "Setup")
usual = np.median(setup_features, axis=0)
for features, true_x, true_y in clips:
    user_rows.append((features - usual, (true_x, true_y)))
models = train()
closed_limit = 0.5 * (usual[2] + usual[5]) / 2
history = deque(maxlen=15)
positions = deque()
smooth_position = None
closed_since = None
clicked = False
anchor = None
frame_count = 0
print("Running. q = quit, a = add my data, t = test pointer error.")
while True:
    frame, features = read_features(cap, landmarker)
    if frame is None:
        break
    now = time.time()
    frame_count += 1
    text = "tracking"
    if features is not None:
        closed = eyes_closed(features)
        if not closed:
            if closed_since is not None:
                closed_since = None
                clicked = False
                history.clear()
            history.append(features)
            if len(history) >= 3:
                fx, fy = predict(models, np.median(history, axis=0) - usual)
                target = np.array([fx * screen_w, fy * screen_h])
                if smooth_position is None:
                    smooth_position = target
                else:
                    smooth_position = 0.7 * smooth_position + 0.3 * target
                if not args.nomove:
                    pyautogui.moveTo(int(smooth_position[0]), int(smooth_position[1]))
                if frame_count % 15 == 0:
                    print("x %.2f y %.2f | openness %.2f limit %.2f" % (fx, fy, (features[2] + features[5]) / 2, closed_limit))
                positions.append((now, int(smooth_position[0]), int(smooth_position[1])))
                while now - positions[0][0] > 2.0:
                    positions.popleft()
        else:
            if closed_since is None:
                closed_since = now
                anchor = None
                for moment, x, y in positions:
                    if moment <= now - 0.3:
                        anchor = (x, y)
                if anchor is None and len(positions) > 0:
                    anchor = (positions[0][1], positions[0][2])
            held = now - closed_since
            text = "eyes closed %.1f s" % held
            if 0.4 <= held < args.hold:
                progress = (held - 0.4) / (args.hold - 0.4)
                cv2.ellipse(frame, (320, 240), (40, 40), 0, 0, int(360 * progress), (0, 255, 0), 5)
            if args.hold <= held < 2.0 and not clicked and anchor is not None:
                if not args.nomove:
                    pyautogui.click(anchor[0], anchor[1])
                play_click_sound()
                print("CLICK")
                clicked = True
            if held >= 2.0:
                text = "closed over 2 s - open eyes to continue"
    else:
        text = "face not found"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("camera", cv2.resize(frame, (640, 480)))
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("t"):
        test_clips, ignore = record_round(cap, landmarker, "Test")
        if test_clips is not None:
            print("Pointer error on this test: %.2f cm" % round_error_cm(models, test_clips, usual))
    if key == ord("a"):
        round_a, ignore = record_round(cap, landmarker, "Add my data (round 1)")
        round_b, ignore = record_round(cap, landmarker, "Check (round 2)")
        if round_a is not None and round_b is not None:
            before = round_error_cm(models, round_b, usual)
            for features_a, true_x, true_y in round_a:
                user_rows.append((features_a - usual, (true_x, true_y)))
            models = train()
            after = round_error_cm(models, round_b, usual)
            print("Add my data: error before %.2f cm, after %.2f cm (round 2 is only for checking, not added)" % (before, after))
cap.release()
cv2.destroyAllWindows()
