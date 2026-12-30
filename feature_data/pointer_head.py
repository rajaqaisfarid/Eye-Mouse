
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data_module/exports/landmarks.csv")
df = df[(df["face_detected"] == 1) & df["label"].str.startswith("dot_")].copy()

# outer eye corners: 33 and 263
dx = df["lm_x_263"] - df["lm_x_33"]
dy = df["lm_y_263"] - df["lm_y_33"]
df["eye_x"] = (df["lm_x_33"] + df["lm_x_263"]) / 2
df["eye_y"] = (df["lm_y_33"] + df["lm_y_263"]) / 2
df["eye_dist"] = np.hypot(dx, dy)
df["tilt"] = np.arctan2(dy, dx)
df["turn"] = (df["lm_z_263"] - df["lm_z_33"]) / df["eye_dist"]
head = ["eye_x", "eye_y", "eye_dist", "tilt", "turn"]

keys = ["person_id", "session_condition", "label", "clip_id"]
clips = pd.read_csv("data_module/exports/features_pointer.csv")
clips = clips.merge(df.groupby(keys)[head].median().reset_index(), on=keys)

features = ["right_iris_h", "right_iris_v", "right_openness",
            "left_iris_h", "left_iris_v", "left_openness"] + head
usual = clips.groupby(["person_id", "session_condition"])[features].transform("median")
clips[features] = clips[features] - usual
clips.to_csv("data_module/exports/features_pointer_final.csv", index=False)

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
pred = cross_val_predict(model, clips[features], clips["label"],
                         groups=clips["person_id"], cv=LeaveOneGroupOut())
print(clips.shape)
print("accuracy:", round((clips["label"] == pred).mean(), 3))
