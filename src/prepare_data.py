"""
Convert Pascal VOC annotations to YOLO format and build train/val/test splits.
Sources:
  - number_Plate_raw/
  - train_image/train_image/
  - Test Image/Test Image/
"""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset_yolo"
CLASS_NAME = "license_plate"
# Normalize any VOC object name into a single plate class
ALIAS = {"license_plate", "test_image", "number_plate", "plate", "lp"}


def find_image(xml_path: Path, folder: Path) -> Path | None:
    stem = xml_path.stem
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        cand = folder / f"{stem}{ext}"
        if cand.exists():
            return cand
    # Some XMLs name a different filename
    try:
        root = ET.parse(xml_path).getroot()
        fname = root.findtext("filename")
        if fname:
            cand = folder / fname
            if cand.exists():
                return cand
            # try stem match with any extension
            stem2 = Path(fname).stem
            for ext in (".jpg", ".jpeg", ".png"):
                cand = folder / f"{stem2}{ext}"
                if cand.exists():
                    return cand
    except ET.ParseError:
        pass
    return None


def parse_voc(xml_path: Path) -> tuple[int, int, list[tuple[float, float, float, float]]] | None:
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return None

    size = root.find("size")
    if size is None:
        return None
    w = int(float(size.findtext("width", "0")))
    h = int(float(size.findtext("height", "0")))
    if w <= 0 or h <= 0:
        return None

    boxes: list[tuple[float, float, float, float]] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower().replace(" ", "_")
        if name not in ALIAS:
            # still accept unknown single-box labels as plate if only one class used
            if name and name not in ALIAS:
                name = CLASS_NAME  # force single-class plate detection
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))
        xmin = max(0.0, min(xmin, w - 1))
        ymin = max(0.0, min(ymin, h - 1))
        xmax = max(xmin + 1, min(xmax, w))
        ymax = max(ymin + 1, min(ymax, h))
        cx = ((xmin + xmax) / 2.0) / w
        cy = ((ymin + ymax) / 2.0) / h
        bw = (xmax - xmin) / w
        bh = (ymax - ymin) / h
        if bw <= 0 or bh <= 0:
            continue
        boxes.append((cx, cy, bw, bh))

    if not boxes:
        return None
    return w, h, boxes


def collect_pairs() -> list[tuple[Path, Path]]:
    sources = [
        ROOT / "number_Plate_raw",
        ROOT / "train_image" / "train_image",
        ROOT / "Test Image" / "Test Image",
    ]
    pairs: list[tuple[Path, Path]] = []
    seen: set[str] = set()

    for folder in sources:
        if not folder.exists():
            print(f"[skip] missing folder: {folder}")
            continue
        for xml_path in sorted(folder.glob("*.xml")):
            img = find_image(xml_path, folder)
            if img is None:
                continue
            parsed = parse_voc(xml_path)
            if parsed is None:
                continue
            # content-hash de-dupe (same image may appear in multiple folders)
            digest = hashlib.md5(img.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            pairs.append((img, xml_path))

    return pairs


def write_yolo_label(out_txt: Path, boxes: list[tuple[float, float, float, float]]) -> None:
    lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cx, cy, bw, bh in boxes]
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_resized(src: Path, dst: Path, max_side: int = 1280) -> None:
    """Resize long side to max_side (YOLO labels stay valid; they are normalized)."""
    img = cv2.imread(str(src))
    if img is None:
        shutil.copy2(src, dst)
        return
    h, w = img.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    # always write jpg for smaller disk + faster IO
    dst = dst.with_suffix(".jpg")
    cv2.imwrite(str(dst), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def prepare(
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
    max_side: int = 1280,
) -> dict:
    random.seed(seed)
    pairs = collect_pairs()
    if not pairs:
        raise RuntimeError("No labeled image/XML pairs found.")

    random.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }

    if OUT.exists():
        shutil.rmtree(OUT)

    stats = {}
    for split, items in splits.items():
        img_dir = OUT / "images" / split
        lbl_dir = OUT / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        kept = 0
        for img_path, xml_path in items:
            parsed = parse_voc(xml_path)
            if parsed is None:
                continue
            _, _, boxes = parsed
            stem = f"{split}_{img_path.stem}"
            dst_img = img_dir / f"{stem}.jpg"
            dst_lbl = lbl_dir / f"{stem}.txt"
            save_resized(img_path, dst_img, max_side=max_side)
            write_yolo_label(dst_lbl, boxes)
            kept += 1
        stats[split] = kept

    data_yaml = {
        "path": str(OUT.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: CLASS_NAME},
    }
    cfg_path = ROOT / "configs" / "data.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print("=== Dataset prepared ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  total: {sum(stats.values())}")
    print(f"  config: {cfg_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare YOLO dataset for plate detection")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-side", type=int, default=1280, help="Resize long image side")
    args = parser.parse_args()
    prepare(args.train_ratio, args.val_ratio, args.seed, args.max_side)


if __name__ == "__main__":
    main()
