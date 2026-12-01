"""
Aggregates peak validation Dice rows from all log.csv files under --runs-dir.
"""
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="./runs")
    args = ap.parse_args()

    runs_path = Path(args.runs_dir)
    if not runs_path.exists():
        raise SystemExit(f"Directory '{runs_path}' not found.")

    summary = []
    for model_dir in sorted(runs_path.iterdir()):
        log_file = model_dir / "log.csv"
        if model_dir.is_dir() and log_file.exists():
            df = pd.read_csv(log_file)
            best_row = df.iloc[df["val_dice"].idxmax()].to_dict()
            best_row["Model"] = model_dir.name
            summary.append(best_row)

    if not summary:
        raise SystemExit(f"No log.csv files found under '{runs_path}'.")

    ordered_cols = ["Model", "epoch", "val_dice", "val_iou", "val_hd95", "val_sens", "val_spec", "train_loss"]
    summary_df = pd.DataFrame(summary)
    cols = [c for c in ordered_cols if c in summary_df.columns]
    summary_df = summary_df[cols].set_index("Model").sort_values(by="val_dice", ascending=False)
    print(summary_df.to_markdown(floatfmt=".4f"))


if __name__ == "__main__":
    main()
