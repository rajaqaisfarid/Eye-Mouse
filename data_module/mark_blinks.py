import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data_module/exports/landmarks.csv")
    parser.add_argument("--out", default="data_module/exports/blink_intervals.csv")
    parser.add_argument("--ear-thresh", type=float, default=0.20)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    sub = df[df["label"].isin(["normal_blink", "held_blink"])].copy()
    if sub.empty:
        print("[INFO] No blink clips found yet.")
        return

    ear_l = (sub["lm_y_145"] - sub["lm_y_159"]).abs() / ((sub["lm_x_133"] - sub["lm_x_33"]).abs() + 1e-6)
    ear_r = (sub["lm_y_374"] - sub["lm_y_386"]).abs() / ((sub["lm_x_263"] - sub["lm_x_362"]).abs() + 1e-6)
    sub["ear_mean"] = 0.5 * (ear_l + ear_r)
    sub["is_closed"] = (sub["face_detected"] == 1) & (sub["ear_mean"] < args.ear_thresh)

    intervals = []
    for clip_id, g in sub.sort_values(["clip_id", "frame_idx"]).groupby("clip_id"):
        g = g.reset_index(drop=True)
        closed = g["is_closed"].to_numpy()
        i = 0
        while i < len(closed):
            if closed[i]:
                start = i
                while i < len(closed) and closed[i]:
                    i += 1
                end = i - 1
                t0 = g.loc[start, "timestamp_ms"]
                t1 = g.loc[end, "timestamp_ms"]
                intervals.append({
                    "person_id": g.loc[0, "person_id"],
                    "session_condition": g.loc[0, "session_condition"],
                    "label": g.loc[0, "label"],
                    "clip_id": clip_id,
                    "start_frame": int(g.loc[start, "frame_idx"]),
                    "end_frame": int(g.loc[end, "frame_idx"]),
                    "duration_s": round((t1 - t0) / 1000.0, 3),
                })
            else:
                i += 1

    out_df = pd.DataFrame(intervals)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"[SAVED] {out_path} ({len(out_df)} intervals)")
    if not out_df.empty:
        print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()