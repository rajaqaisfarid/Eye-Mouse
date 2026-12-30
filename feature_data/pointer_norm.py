import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

clips = pd.read_csv("data_module/exports/features_pointer.csv")
features = ["right_iris_h", "right_iris_v", "right_openness",
            "left_iris_h", "left_iris_v", "left_openness"]
usual = clips.groupby(["person_id", "session_condition"])[features].transform("median")
X = clips[features] - usual

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
pred = cross_val_predict(model, X, clips["label"],
                         groups=clips["person_id"], cv=LeaveOneGroupOut())
print("accuracy:", round((clips["label"] == pred).mean(), 3))
