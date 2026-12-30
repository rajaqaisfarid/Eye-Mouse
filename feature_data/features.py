import numpy as np
import pandas as pd

df = pd.read_csv("data_module/exports/landmarks.csv", nrows=200)
row = df[df["face_detected"] == 1].iloc[0]

def point(i):
    return np.array([row[f"lm_x_{i}"], row[f"lm_y_{i}"]])

corner_a, corner_b = point(33), point(133)
top, bottom = point(159), point(145)
iris = point(468)

width = np.linalg.norm(corner_b - corner_a)
middle = (corner_a + corner_b) / 2

iris_h = (iris[0] - corner_a[0]) / (corner_b[0] - corner_a[0])
iris_v = (iris[1] - middle[1]) / width
openness = np.linalg.norm(bottom - top) / width

print(row["person_id"], row["label"])
print("iris_h:", round(iris_h, 3))
print("iris_v:", round(iris_v, 3))
print("openness:", round(openness, 3))
