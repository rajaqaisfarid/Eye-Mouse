import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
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
def forest():
    return RandomForestRegressor(n_estimators=50, random_state=0)
plain, added, stretched = [], [], []
for person in sorted(data["person_id"].unique()):
    test = data[data["person_id"] == person]
    train = data[data["person_id"] != person]
    setup_clips = []
    for label in test["label"].unique():
        setup_clips += list(test[test["label"] == label]["clip_id"].unique()[:2])
    is_setup = test["clip_id"].isin(setup_clips)
    setup = test[is_setup]
    rest = test[~is_setup]
    model_x = forest().fit(train[feature_columns], train["true_x"])
    model_y = forest().fit(train[feature_columns], train["true_y"])
    px = model_x.predict(rest[feature_columns])
    py = model_y.predict(rest[feature_columns])
    plain.append(error_in_cm(rest["true_x"].values, rest["true_y"].values, px, py).mean())
    stretch_x = LinearRegression().fit(model_x.predict(setup[feature_columns]).reshape(-1, 1), setup["true_x"])
    stretch_y = LinearRegression().fit(model_y.predict(setup[feature_columns]).reshape(-1, 1), setup["true_y"])
    sx = np.clip(stretch_x.predict(px.reshape(-1, 1)), 0, 1)
    sy = np.clip(stretch_y.predict(py.reshape(-1, 1)), 0, 1)
    stretched.append(error_in_cm(rest["true_x"].values, rest["true_y"].values, sx, sy).mean())
    both = pd.concat([train, setup])
    weights = np.concatenate([np.ones(len(train)), np.full(len(setup), 20.0)])
    model_x2 = forest().fit(both[feature_columns], both["true_x"], sample_weight=weights)
    model_y2 = forest().fit(both[feature_columns], both["true_y"], sample_weight=weights)
    added.append(error_in_cm(rest["true_x"].values, rest["true_y"].values, model_x2.predict(rest[feature_columns]), model_y2.predict(rest[feature_columns])).mean())
print("Random Forest only:", round(np.mean(plain), 2), "cm")
print("Setup rows added (weight 20, like the live code now):", round(np.mean(added), 2), "cm")
print("Setup used to stretch the answers (scale and shift):", round(np.mean(stretched), 2), "cm")