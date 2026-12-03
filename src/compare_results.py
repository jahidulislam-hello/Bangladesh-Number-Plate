"""
Build comparison tables/plots and pick the best plate-detection model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def load_results(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    for col in ("mAP50", "mAP50-95", "precision", "recall", "train_seconds"):
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def plot_bars(df: pd.DataFrame, out_png: Path) -> None:
    metrics = ["precision", "recall", "mAP50", "mAP50-95"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics):
        ax.bar(df["model"], df[metric], color="#1f77b4")
        ax.set_title(metric)
        ax.set_ylim(0, max(1.0, float(df[metric].max()) * 1.15 if len(df) else 1.0))
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Bangladesh Number Plate — 6 Model Comparison", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=str(OUT / "comparison_raw.json"))
    args = parser.parse_args()

    path = Path(args.input)
    if not path.exists():
        raise SystemExit(f"Missing {path}. Train first: python src/train_compare.py")

    OUT.mkdir(parents=True, exist_ok=True)
    df = load_results(path)
    # Rank primarily by mAP50, then mAP50-95
    df = df.sort_values(["mAP50", "mAP50-95", "precision"], ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    csv_path = OUT / "model_comparison.csv"
    xlsx_path = OUT / "model_comparison.xlsx"
    md_path = OUT / "BEST_MODEL.md"
    png_path = OUT / "model_comparison.png"

    df.to_csv(csv_path, index=False)
    try:
        df.to_excel(xlsx_path, index=False)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] excel export skipped: {e}")

    plot_bars(df, png_path)

    best = df.iloc[0]
    lines = [
        "# Best Model Report",
        "",
        f"**Best model:** `{best['model']}`",
        "",
        "## Metrics",
        f"- Precision: **{best['precision']:.4f}**",
        f"- Recall: **{best['recall']:.4f}**",
        f"- mAP@0.50: **{best['mAP50']:.4f}**",
        f"- mAP@0.50:0.95: **{best['mAP50-95']:.4f}**",
        f"- Weights: `{best.get('best_weights', '')}`",
        "",
        "## Full ranking (higher mAP50 is better)",
        "",
        "| Rank | Model | Precision | Recall | mAP50 | mAP50-95 |",
        "|-----:|-------|----------:|-------:|------:|---------:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {int(r['rank'])} | {r['model']} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['mAP50']:.4f} | {r['mAP50-95']:.4f} |"
        )
    lines += [
        "",
        "## How ranking works",
        "Models are ranked by **mAP50** (primary), then **mAP50-95**, then precision.",
        "Use the best weights for inference: `python src/infer.py --source <image>`",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(df[["rank", "model", "precision", "recall", "mAP50", "mAP50-95"]].to_string(index=False))
    print(f"\nBEST MODEL => {best['model']} (mAP50={best['mAP50']:.4f})")
    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
