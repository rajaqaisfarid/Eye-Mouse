# AI assisted, Claude, 30 Dec 2026
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
data = pd.read_csv("data_module/exports/features_pointer_final.csv")
dot_positions = {}
for number in range(1, 10):
    row = (number - 1) // 3
    column = (number - 1) % 3
    dot_positions["dot_" + str(number)] = (0.15 + 0.35 * column, 0.15 + 0.35 * row)
data["true_x"] = data["label"].map(lambda name: dot_positions[name][0])
data["true_y"] = data["label"].map(lambda name: dot_positions[name][1])
screen_width_cm = 29.44
screen_height_cm = 16.56
feature_columns = [c for c in data.columns if c not in ["person_id", "session_condition", "label", "clip_id", "true_x", "true_y"]]
def error_in_cm(true_x, true_y, predicted_x, predicted_y):
    dx = (true_x - predicted_x) * screen_width_cm
    dy = (true_y - predicted_y) * screen_height_cm
    return np.sqrt(dx ** 2 + dy ** 2)
def make_model(name):
    if name == "Linear Regression":
        return LinearRegression()
    if name == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5))
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=50, random_state=0)
    return make_pipeline(StandardScaler(), SVR())
def smooth(test, values):
    table = pd.DataFrame({"clip": test["clip_id"].values, "value": values})
    return table.groupby("clip")["value"].transform(lambda s: s.rolling(5, min_periods=1).mean()).values
def run(name, use_setup, use_smooth):
    errors = []
    for person in sorted(data["person_id"].unique()):
        test = data[data["person_id"] == person]
        train = data[data["person_id"] != person]
        if use_setup:
            setup_clips = []
            for label in test["label"].unique():
                setup_clips += list(test[test["label"] == label]["clip_id"].unique()[:2])
            is_setup = test["clip_id"].isin(setup_clips)
            train = pd.concat([train, test[is_setup]])
            test = test[~is_setup]
        model_x = make_model(name).fit(train[feature_columns], train["true_x"])
        model_y = make_model(name).fit(train[feature_columns], train["true_y"])
        predicted_x = model_x.predict(test[feature_columns])
        predicted_y = model_y.predict(test[feature_columns])
        if use_smooth:
            predicted_x = smooth(test, predicted_x)
            predicted_y = smooth(test, predicted_y)
        errors.append(error_in_cm(test["true_x"].values, test["true_y"].values, predicted_x, predicted_y).mean())
    return np.mean(errors)
print("Baseline (always centre):", round(error_in_cm(data["true_x"], data["true_y"], 0.5, 0.5).mean(), 2), "cm")
print("Model | normal | with 20 s setup | setup + smoothing")
for name in ["Linear Regression", "KNN", "Random Forest", "SVR"]:
    print(name, "|", round(run(name, False, False), 2), "|", round(run(name, True, False), 2), "|", round(run(name, True, True), 2))