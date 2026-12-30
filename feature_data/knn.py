import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("data_module/exports/features_clips.csv").dropna()
X = df[["min_open", "mean_open", "std_open", "closed_ms"]]
y = df["label"]
people = df["person_id"]

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
pred = cross_val_predict(model, X, y, groups=people, cv=LeaveOneGroupOut())

print(classification_report(y, pred, digits=3))
print(confusion_matrix(y, pred))
print((y == pred).groupby(people).mean().round(3))

# AI assisted: Claude, 29 December 2026
for k in [3, 5, 9, 15, 25, 41]:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    p = cross_val_predict(m, X, y, groups=people, cv=LeaveOneGroupOut())
    print(k, round((y == p).mean(), 3))
