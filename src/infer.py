"""
Detect Bangladesh number plates with the best (or chosen) trained model.
Optionally OCR the cropped plate text with EasyOCR (bn+en).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def resolve_weights(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise SystemExit(f"Weights not found: {p}")
        return p

    raw = ROOT / "outputs" / "comparison_raw.json"
    if raw.exists():
        data = json.loads(raw.read_text(encoding="utf-8"))
        data = sorted(
            [d for d in data if d.get("best_weights")],
            key=lambda d: (d.get("mAP50", 0), d.get("mAP50-95", 0)),
            reverse=True,
        )
        if data:
            p = Path(data[0]["best_weights"])
            if p.exists():
                print(f"Using best model weights: {data[0].get('model')} -> {p}")
                return p

    # fallback: any best.pt under runs
    candidates = sorted((ROOT / "runs" / "detect").glob("*/weights/best.pt"))
    if candidates:
        print(f"Using fallback weights: {candidates[-1]}")
        return candidates[-1]
    raise SystemExit("No trained weights found. Run training first.")


def ocr_plate(crop_bgr, reader):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    result = reader.readtext(rgb, detail=1, paragraph=False)
    texts = []
    for item in result:
        # easyocr: (bbox, text, conf)
        if len(item) >= 3:
            texts.append((item[1], float(item[2])))
        elif len(item) == 2:
            texts.append((item[1], 1.0))
    texts.sort(key=lambda x: x[1], reverse=True)
    joined = " ".join(t for t, _ in texts).strip()
    conf = float(sum(c for _, c in texts) / len(texts)) if texts else 0.0
    return joined, conf


def main() -> None:
    parser = argparse.ArgumentParser(description="Plate detection (+ optional OCR)")
    parser.add_argument("--source", required=True, help="Image/video/folder path")
    parser.add_argument("--weights", default=None, help="Path to .pt weights")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--ocr", action="store_true", help="Read plate text with EasyOCR")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "predictions"))
    args = parser.parse_args()

    from ultralytics import YOLO
    import torch

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    weights = resolve_weights(args.weights)
    model = YOLO(str(weights))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    reader = None
    if args.ocr:
        import easyocr

        print("Loading EasyOCR (bn + en)...")
        reader = easyocr.Reader(["bn", "en"], gpu=(device != "cpu"))

    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=device,
        save=True,
        project=str(out_dir),
        name="detect",
        exist_ok=True,
    )

    summary = []
    for r in results:
        img = r.orig_img.copy()
        plates = []
        if r.boxes is not None and len(r.boxes):
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                x1, y1, x2, y2 = xyxy.tolist()
                crop = img[max(0, y1) : y2, max(0, x1) : x2]
                text, ocr_conf = ("", 0.0)
                if reader is not None and crop.size > 0:
                    text, ocr_conf = ocr_plate(crop, reader)
                    cv2.putText(
                        img,
                        text or f"{conf:.2f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                plates.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "det_conf": conf,
                        "text": text,
                        "ocr_conf": ocr_conf,
                    }
                )
        item = {"image": str(getattr(r, "path", "")), "plates": plates}
        summary.append(item)
        print(item)

    (out_dir / "infer_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Predictions saved under: {out_dir / 'detect'}")


if __name__ == "__main__":
    main()
