import numpy as np
import pandas as pd

df = pd.read_csv("data_module/exports/landmarks.csv")
df = df[df["face_detected"] == 1]

def xy(i):
    return df[[f"lm_x_{i}", f"lm_y_{i}"]].to_numpy()

keys = ["person_id", "label", "clip_id", "recorded_at",
        "session_condition", "frame_idx", "timestamp_ms"]
out = df[keys].copy()

# corner, corner, top lid, bottom lid, iris
eyes = {"right": (33, 133, 159, 145, 468),
        "left": (362, 263, 386, 374, 473)}

for name, (a, b, top, bottom, iris) in eyes.items():
    width = np.linalg.norm(xy(b) - xy(a), axis=1)
    middle = (xy(a) + xy(b)) / 2
    out[f"{name}_iris_h"] = (xy(iris)[:, 0] - xy(a)[:, 0]) / (xy(b)[:, 0] - xy(a)[:, 0])
    out[f"{name}_iris_v"] = (xy(iris)[:, 1] - middle[:, 1]) / width
    out[f"{name}_openness"] = np.linalg.norm(xy(bottom) - xy(top), axis=1) / width

out.to_csv("data_module/exports/features_frames.csv", index=False)
print(out.shape)
print(out.groupby("label")[["right_openness", "left_openness"]].median().round(3))
