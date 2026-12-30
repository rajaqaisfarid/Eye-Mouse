import pandas as pd

df = pd.read_csv("data_module/exports/features_frames.csv")
df = df[df["label"].isin(["normal_blink", "held_blink"])]
df["openness"] = (df["right_openness"] + df["left_openness"]) / 2

def clip_features(clip):
    clip = clip.sort_values("timestamp_ms")
    o = clip["openness"]
    closed = o < 0.6 * o.quantile(0.9)
    step = clip["timestamp_ms"].diff().fillna(0)
    return pd.Series({
        "min_open": o.min(),
        "mean_open": o.mean(),
        "std_open": o.std(),
        "closed_ms": step[closed].sum(),
    })

keys = ["person_id", "session_condition", "label", "clip_id"]
clips = df.groupby(keys)[["timestamp_ms", "openness"]].apply(clip_features).reset_index()

clips.to_csv("data_module/exports/features_clips.csv", index=False)
print(clips.shape)
print(clips.groupby("label")[["min_open", "closed_ms"]].median().round(3))
