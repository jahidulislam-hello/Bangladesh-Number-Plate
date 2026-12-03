"""
A-Z pipeline for Bangladesh number plate recognition + 6-model comparison.

Steps:
  1) Prepare YOLO dataset from VOC folders
  2) Train 6 models
  3) Compare metrics and pick the best
  4) Optional demo inference on a test image
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}\n")
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full A-Z plate recognition pipeline")
    parser.add_argument("--quick", action="store_true", help="Smoke test (3 epochs)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-infer", action="store_true")
    parser.add_argument("--ocr", action="store_true", help="Run OCR on demo inference")
    args = parser.parse_args()

    if not args.skip_prepare:
        run([PY, "src/prepare_data.py"])

    if not args.skip_train:
        cmd = [PY, "src/train_compare.py"]
        if args.quick:
            cmd.append("--quick")
        if args.epochs is not None:
            cmd += ["--epochs", str(args.epochs)]
        if args.batch is not None:
            cmd += ["--batch", str(args.batch)]
        if args.device:
            cmd += ["--device", args.device]
        run(cmd)

    run([PY, "src/compare_results.py"])

    if not args.skip_infer:
        # pick one test image if available
        candidates = list((ROOT / "dataset_yolo" / "images" / "test").glob("*"))
        if not candidates:
            candidates = list((ROOT / "Test Image" / "Test Image").glob("*.jpg"))
        if candidates:
            src = str(candidates[0])
            cmd = [PY, "src/infer.py", "--source", src]
            if args.ocr:
                cmd.append("--ocr")
            run(cmd)
        else:
            print("[warn] No demo image found for inference.")

    print("\n=== PIPELINE COMPLETE ===")
    print(f"Open: {ROOT / 'outputs' / 'BEST_MODEL.md'}")
    print(f"Open: {ROOT / 'outputs' / 'model_comparison.csv'}")


if __name__ == "__main__":
    main()
