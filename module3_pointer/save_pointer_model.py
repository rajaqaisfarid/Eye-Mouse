import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
data = pd.read_csv("data_module/exports/features_pointer_final.csv")
dot_positions = {}
for number in range(1, 10):
    row = (number - 1) // 3
    column = (number - 1) % 3
    dot_positions["dot_" + str(number)] = (0.15 + 0.35 * column, 0.15 + 0.35 * row)
data["true_x"] = data["label"].map(lambda name: dot_positions[name][0])
data["true_y"] = data["label"].map(lambda name: dot_positions[name][1])
feature_columns = [c for c in data.columns if c not in ["person_id", "session_condition", "label", "clip_id", "true_x", "true_y"]]
model_x = RandomForestRegressor(n_estimators=50, random_state=0).fit(data[feature_columns], data["true_x"])
model_y = RandomForestRegressor(n_estimators=50, random_state=0).fit(data[feature_columns], data["true_y"])
joblib.dump((model_x, model_y), "module3_pointer/pointer_rf_model.joblib")
print("Saved pointer_rf_model.joblib")