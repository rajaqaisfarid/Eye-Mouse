import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
clips = pd.read_csv("data_module/exports/features_pointer_final.csv")
frames = pd.read_csv("data_module/exports/features_frames.csv")
frame_columns = ["right_iris_h", "right_iris_v", "right_openness", "left_iris_h", "left_iris_v", "left_openness"]
head_columns = ["eye_x", "eye_y", "eye_dist", "tilt", "turn"]
frames = frames[["person_id", "session_condition", "clip_id", "frame_idx"] + frame_columns]
head = clips[["clip_id", "label"] + head_columns]
data = frames.merge(head, on="clip_id")
data = data.dropna().sort_values(["clip_id", "frame_idx"]).reset_index(drop=True)
dot_positions = {}
for number in range(1, 10):
    row = (number - 1) // 3
    column = (number - 1) % 3
    dot_positions["dot_" + str(number)] = (0.15 + 0.35 * column, 0.15 + 0.35 * row)
data["true_x"] = data["label"].map(lambda name: dot_positions[name][0])
data["true_y"] = data["label"].map(lambda name: dot_positions[name][1])
screen_width_cm = 29.44
screen_height_cm = 16.56
feature_columns = frame_columns + head_columns
def error_in_cm(true_x, true_y, predicted_x, predicted_y):
    dx = (true_x - predicted_x) * screen_width_cm
    dy = (true_y - predicted_y) * screen_height_cm
    return np.sqrt(dx ** 2 + dy ** 2)
def make_model(name):
    if name == "Linear Regression":
        return LinearRegression()
    return RandomForestRegressor(n_estimators=20, min_samples_leaf=5, random_state=0)
def prepare(window):
    table = data.copy()
    for column in frame_columns:
        table[column] = table.groupby("clip_id")[column].transform(lambda s: s.rolling(window, min_periods=1).median())
    usual = table.groupby(["person_id", "session_condition"])[frame_columns].transform("median")
    table[frame_columns] = table[frame_columns] - usual
    return table
print("Frames used:", len(data), "Clips:", data["clip_id"].nunique())
print("Model | window 1 | window 5 | window 15 | window 30")
for name in ["Linear Regression", "Random Forest"]:
<<<<<<< HEAD
    line = name
    for window in [1, 5, 15, 30]:
        table = prepare(window)
        errors = []
        for person in sorted(table["person_id"].unique()):
            test = table[table["person_id"] == person]
            train = table[table["person_id"] != person].iloc[::5]
            model_x = make_model(name).fit(train[feature_columns], train["true_x"])
            model_y = make_model(name).fit(train[feature_columns], train["true_y"])
            px = model_x.predict(test[feature_columns])
            py = model_y.predict(test[feature_columns])
            errors.append(error_in_cm(test["true_x"].values, test["true_y"].values, px, py).mean())
        line = line + " | " + str(round(np.mean(errors), 2))
    print(line)
=======
    raw, five, fifteen = [], [], []
    for person in sorted(data["person_id"].unique()):
        test = data[data["person_id"] == person]
        train = data[data["person_id"] != person].iloc[::5]
        model_x = make_model(name).fit(train[feature_columns], train["true_x"])
        model_y = make_model(name).fit(train[feature_columns], train["true_y"])
        px = model_x.predict(test[feature_columns])
        py = model_y.predict(test[feature_columns])
        raw.append(error_in_cm(test["true_x"].values, test["true_y"].values, px, py).mean())
        five.append(error_in_cm(test["true_x"].values, test["true_y"].values, smooth(test, px, 5), smooth(test, py, 5)).mean())
        fifteen.append(error_in_cm(test["true_x"].values, test["true_y"].values, smooth(test, px, 15), smooth(test, py, 15)).mean())
    print(name, "|", round(np.mean(raw), 2), "|", round(np.mean(five), 2), "|", round(np.mean(fifteen), 2))
>>>>>>> 3354e0649e38e00f7ecddaa1a1a8b578ed56a5a5
