"""
Train 6 detection models on the prepared YOLO plate dataset and save metrics.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_models_cfg() -> dict:
    with (ROOT / "configs" / "models.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_one(
    name: str,
    weights: str,
    data_yaml: Path,
    epochs: int,
    imgsz: int,
    batch: int,
    patience: int,
    workers: int,
    seed: int,
    device: str,
    project: Path,
) -> dict:
    from ultralytics import YOLO

    print(f"\n{'=' * 60}\nTraining {name} ({weights})\n{'=' * 60}")
    model = YOLO(weights)
    t0 = time.time()
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        workers=workers,
        seed=seed,
        device=device,
        project=str(project),
        name=name.replace(" ", "_"),
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )
    elapsed = time.time() - t0

    # Prefer validation metrics from trainer
    metrics = {}
    try:
        val = model.val(data=str(data_yaml), split="test", imgsz=imgsz, device=device, plots=True)
        metrics = {
            "precision": float(val.box.mp),
            "recall": float(val.box.mr),
            "mAP50": float(val.box.map50),
            "mAP50-95": float(val.box.map),
        }
    except Exception as e:  # noqa: BLE001
        print(f"[warn] test eval failed for {name}: {e}")
        # fallback to last train metrics if available
        try:
            metrics = {
                "precision": float(results.results_dict.get("metrics/precision(B)", 0)),
                "recall": float(results.results_dict.get("metrics/recall(B)", 0)),
                "mAP50": float(results.results_dict.get("metrics/mAP50(B)", 0)),
                "mAP50-95": float(results.results_dict.get("metrics/mAP50-95(B)", 0)),
            }
        except Exception:  # noqa: BLE001
            metrics = {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50-95": 0.0}

    run_dir = project / name.replace(" ", "_")
    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    row = {
        "model": name,
        "weights": weights,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "train_seconds": round(elapsed, 2),
        "best_weights": str(best if best.exists() else last),
        **metrics,
    }
    print(f"[{name}] mAP50={row.get('mAP50', 0):.4f} mAP50-95={row.get('mAP50-95', 0):.4f}")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare 6 plate detectors")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, help="cpu / 0 / 0,1")
    parser.add_argument("--only", type=str, default=None, help="Train one model by name, e.g. YOLOv8n")
    parser.add_argument("--quick", action="store_true", help="3 epochs, imgsz 416 smoke test")
    args = parser.parse_args()

    cfg = load_models_cfg()
    defaults = cfg["train_defaults"]
    data_yaml = ROOT / "configs" / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit("configs/data.yaml missing. Run: python src/prepare_data.py")

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    epochs = 3 if args.quick else (args.epochs or defaults["epochs"])
    imgsz = args.imgsz or (416 if args.quick else defaults["imgsz"])
    batch = args.batch or (4 if device == "cpu" else defaults["batch"])
    patience = 5 if args.quick else defaults["patience"]
    workers = defaults.get("workers", 2)
    seed = defaults.get("seed", 42)
    project = ROOT / defaults.get("project", "runs/detect")
    project.mkdir(parents=True, exist_ok=True)

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    models = cfg["models"]
    if args.only:
        models = [m for m in models if m["name"].lower() == args.only.lower()]
        if not models:
            raise SystemExit(f"Model not found: {args.only}")

    results = []
    for m in models:
        try:
            row = train_one(
                name=m["name"],
                weights=m["weights"],
                data_yaml=data_yaml,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                patience=patience,
                workers=workers,
                seed=seed,
                device=device,
                project=project,
            )
            results.append(row)
            # incremental save
            with (out_dir / "comparison_raw.json").open("w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {m['name']} failed: {e}")
            results.append(
                {
                    "model": m["name"],
                    "weights": m["weights"],
                    "error": str(e),
                    "mAP50": 0.0,
                    "mAP50-95": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                }
            )

    with (out_dir / "comparison_raw.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw results -> {out_dir / 'comparison_raw.json'}")
    print("Next: python src/compare_results.py")


if __name__ == "__main__":
    main()
