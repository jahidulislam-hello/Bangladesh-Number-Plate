# Bangladesh Number Plate Recognition — 6 Model Comparison

End-to-end pipeline: prepare data → train 6 detectors → compare accuracy → detect (+ optional OCR).

## Dataset folders used

| Folder | Role |
|--------|------|
| `number_Plate_raw/` | VOC plate boxes |
| `train_image/train_image/` | VOC plate boxes |
| `Test Image/Test Image/` | VOC plate boxes |
| `archive/` | Extra raw photos (not labeled; unused for training) |
| `LP/` | Character-level YOLO set (optional future OCR training) |

All VOC labels are normalized to a single class: **`license_plate`**.

## Six models compared

1. YOLOv5n  
2. YOLOv8n  
3. YOLOv9t  
4. YOLOv10n  
5. YOLO11n  
6. RT-DETR-l  

Ranking metric: **mAP50** (then mAP50-95, then precision).

## Setup

```powershell
cd C:\AV\bangladesh_number_plate_recognize
py -3 -m pip install -r requirements.txt
```

## A–Z one command

**Quick smoke test (3 epochs, CPU-friendly):**
```powershell
py -3 src/run_all.py --quick
```

**Full training (recommended when you have time / GPU):**
```powershell
py -3 src/run_all.py --epochs 50 --batch 8 --device 0
```

On CPU only:
```powershell
py -3 src/run_all.py --epochs 30 --batch 2 --device cpu
```

## Step-by-step

```powershell
# 1) Build YOLO dataset
py -3 src/prepare_data.py

# 2) Train all 6 models
py -3 src/train_compare.py --epochs 50

# 3) Compare & pick best
py -3 src/compare_results.py

# 4) Detect plates on an image (uses best weights automatically)
py -3 src/infer.py --source "Test Image\Test Image\test1.jpg"

# 5) Detect + read plate text (EasyOCR bn+en)
py -3 src/infer.py --source "Test Image\Test Image\test1.jpg" --ocr
```

Train only one model:
```powershell
py -3 src/train_compare.py --only YOLOv8n --epochs 50
```

## Outputs

| File | Meaning |
|------|---------|
| `outputs/BEST_MODEL.md` | Winner + ranking |
| `outputs/model_comparison.csv` | Metrics table |
| `outputs/model_comparison.png` | Bar charts |
| `outputs/comparison_raw.json` | Raw train/eval JSON |
| `runs/detect/<Model>/weights/best.pt` | Trained weights |
| `dataset_yolo/` | Prepared YOLO train/val/test |

## Notes

- This machine may be **CPU-only**; full 6-model training is slow. Use `--quick` first, then full epochs overnight or on a GPU PC.
- Plate **detection** accuracy is compared via mAP. Text OCR quality depends on EasyOCR and image clarity.
- `LP/` character labels can be used later for a dedicated Bangla character detector.
