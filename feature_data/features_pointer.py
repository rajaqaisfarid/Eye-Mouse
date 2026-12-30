import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data_module/exports/features_frames.csv")
df = df[df["label"].str.startswith("dot_")]

features = ["right_iris_h", "right_iris_v", "right_openness",
            "left_iris_h", "left_iris_v", "left_openness"]
keys = ["person_id", "session_condition", "label", "clip_id"]
clips = df.groupby(keys)[features].median().reset_index()
clips.to_csv("data_module/exports/features_pointer.csv", index=False)

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
pred = cross_val_predict(model, clips[features], clips["label"],
                         groups=clips["person_id"], cv=LeaveOneGroupOut())
print(clips.shape)
print("accuracy:", round((clips["label"] == pred).mean(), 3))
