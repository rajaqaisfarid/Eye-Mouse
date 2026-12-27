import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_clip_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["face_detected"] == 1].copy()
    if d.empty:
        raise ValueError("No rows with face_detected == 1.")

    d["ear_l"] = (d["lm_y_145"] - d["lm_y_159"]).abs() / (
        (d["lm_x_133"] - d["lm_x_33"]).abs() + 1e-6
    )
    d["ear_r"] = (d["lm_y_374"] - d["lm_y_386"]).abs() / (
        (d["lm_x_263"] - d["lm_x_362"]).abs() + 1e-6
    )
    d["ear_mean"] = 0.5 * (d["ear_l"] + d["ear_r"])
    d["iris_x"] = 0.5 * (d["lm_x_468"] + d["lm_x_473"])
    d["iris_y"] = 0.5 * (d["lm_y_468"] + d["lm_y_473"])

    clips = (
        d.groupby(["clip_id", "person_id", "session_condition", "label"], as_index=False)
        .agg(
            ear_mean=("ear_mean", "mean"),
            ear_min=("ear_mean", "min"),
            ear_std=("ear_mean", "std"),
            iris_x_mean=("iris_x", "mean"),
            iris_y_mean=("iris_y", "mean"),
            n_frames=("frame_idx", "count"),
            dur_ms=("timestamp_ms", lambda s: max(0, int(s.max() - s.min()))),
        )
    )
    clips["ear_std"] = clips["ear_std"].fillna(0.0)
    return clips


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data_module/exports/landmarks.csv")
    parser.add_argument("--model-out", default="data_module/exports/member1_nb.joblib")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    clips = build_clip_table(df)
    counts = clips["label"].value_counts()
    valid_labels = counts[counts >= 2].index
    clips = clips[clips["label"].isin(valid_labels)].copy()
    if clips["label"].nunique() < 2:
        raise ValueError("Need at least 2 classes with >= 2 clips each.")

    feature_cols = [
        "ear_mean", "ear_min", "ear_std",
        "iris_x_mean", "iris_y_mean", "n_frames", "dur_ms",
    ]
    X = clips[feature_cols]
    y = clips["label"]
    groups = clips["person_id"]

    n_persons = groups.nunique()
    if n_persons >= 2:
        n_splits = min(n_persons, 4)
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X, y, groups))
        mode_name = f"GroupKFold (unseen person, splits={n_splits})"
    else:
        print("[WARN] Only 1 person_id present; using clip-grouped StratifiedKFold for smoke test only.")
        skf = StratifiedKFold(n_splits=min(3, y.value_counts().min()), shuffle=True, random_state=42)
        splits = list(skf.split(X, y))
        mode_name = "StratifiedKFold (single-person smoke test)"

    oof_preds = np.empty(len(y), dtype=object)
    for train_idx, test_idx in splits:
        clf = make_pipeline(StandardScaler(), GaussianNB())
        clf.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_preds[test_idx] = clf.predict(X.iloc[test_idx])

    print(f"Validation: {mode_name}")
    print(f"Clip Accuracy: {accuracy_score(y, oof_preds):.4f}")
    print(classification_report(y, oof_preds, zero_division=0))

    final_model = make_pipeline(StandardScaler(), GaussianNB()).fit(X, y)
    out_path = Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, out_path)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()