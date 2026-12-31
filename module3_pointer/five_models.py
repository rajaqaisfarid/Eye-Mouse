import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
data = pd.read_csv("data_module/exports/features_pointer_final.csv")
feature_columns = [c for c in data.columns if c not in ["person_id", "session_condition", "label", "clip_id"]]
models = {
    "Baseline (most common dot)": DummyClassifier(strategy="most_frequent"),
    "Naive Bayes": GaussianNB(),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=0),
    "Decision Tree": DecisionTreeClassifier(random_state=0),
}
print("Model | accuracy on the unseen person (average of 4)")
for name, model in models.items():
    predicted = cross_val_predict(model, data[feature_columns], data["label"], groups=data["person_id"], cv=LeaveOneGroupOut())
    scores = []
    for person in sorted(data["person_id"].unique()):
        mask = (data["person_id"] == person).values
        scores.append((data["label"][mask] == predicted[mask]).mean())
    print(name, "|", round(np.mean(scores), 3), "| per person:", [round(float(s), 2) for s in scores])
svm = make_pipeline(StandardScaler(), SVC()).fit(data[feature_columns], data["label"])
joblib.dump(svm, "module3_pointer/svm_dot_model.joblib")
print("SVM saved with joblib")