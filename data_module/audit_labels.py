import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data_module/exports/landmarks.csv")
    parser.add_argument("--out-table", default="data_module/exports/sample_summary.csv")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"person_id", "label", "clip_id", "recorded_at"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    clip_check = df.groupby("clip_id")[["person_id", "label"]].nunique()
    bad_clips = clip_check[(clip_check["person_id"] > 1) | (clip_check["label"] > 1)]
    if not bad_clips.empty:
        print("[WARN] Mixed clip_ids found:", bad_clips.index.tolist())
    else:
        print("[OK] No mixed clip_ids.")

    summary = (
        df.groupby(["person_id", "session_condition", "label"], dropna=False)
        .agg(
            clips=("clip_id", "nunique"),
            frames=("frame_idx", "count"),
            face_rate=("face_detected", "mean"),
        )
        .reset_index()
    )

    out_path = Path(args.out_table)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    print(f"[SAVED] {out_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()