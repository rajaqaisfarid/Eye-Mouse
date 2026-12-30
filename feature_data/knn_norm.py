import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data_module/exports/features_frames.csv")
df = df[df["label"].isin(["normal_blink", "held_blink"])].copy()
df["openness"] = (df["right_openness"] + df["left_openness"]) / 2
usual = df.groupby(["person_id", "session_condition"])["openness"].transform("quantile", 0.9)
df["openness"] = df["openness"] / usual

rows = []
keys = ["person_id", "session_condition", "label", "clip_id"]
for key, clip in df.groupby(keys):
    clip = clip.sort_values("timestamp_ms")
    o = clip["openness"]
    step = clip["timestamp_ms"].diff().fillna(0)
    rows.append([*key, o.min(), o.mean(), o.std(), step[o < 0.6].sum()])

features = ["min_open", "mean_open", "std_open", "closed_ms"]
clips = pd.DataFrame(rows, columns=keys + features).dropna()

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25))
pred = cross_val_predict(model, clips[features], clips["label"],
                         groups=clips["person_id"], cv=LeaveOneGroupOut())
correct = clips["label"] == pred
print(round(correct.mean(), 3))
print(correct.groupby(clips["person_id"]).mean().round(3))
