# AI assisted, Claude, 30 Dec 2026
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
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
def error_in_cm(true_x, true_y, predicted_x, predicted_y):
    dx = (true_x - predicted_x) * screen_width_cm
    dy = (true_y - predicted_y) * screen_height_cm
    return np.sqrt(dx ** 2 + dy ** 2)
def test_one_person_out(predict_function):
    results = {}
    for person in sorted(data["person_id"].unique()):
        test = data[data["person_id"] == person]
        train = data[data["person_id"] != person]
        predicted_x, predicted_y = predict_function(train, test)
        results[person] = error_in_cm(test["true_x"], test["true_y"], predicted_x, predicted_y).mean()
    return results
def always_centre(train, test):
    return 0.5, 0.5
feature_columns = [c for c in data.columns if c not in ["person_id", "session_condition", "label", "clip_id", "true_x", "true_y"]]
def linear_regression_model(train, test):
    model_x = LinearRegression().fit(train[feature_columns], train["true_x"])
    model_y = LinearRegression().fit(train[feature_columns], train["true_y"])
    return model_x.predict(test[feature_columns]), model_y.predict(test[feature_columns])
baseline = test_one_person_out(always_centre)
linear = test_one_person_out(linear_regression_model)
for person in baseline:
    print(person, "baseline error:", round(baseline[person], 2), "cm, linear regression error:", round(linear[person], 2), "cm")
print("Average baseline error:", round(np.mean(list(baseline.values())), 2), "cm")
print("Average linear regression error:", round(np.mean(list(linear.values())), 2), "cm")