# Best Model Report

**Best model:** `YOLOv8n`

## Metrics
- Precision: **0.9531**
- Recall: **0.7752**
- mAP@0.50: **0.8645**
- mAP@0.50:0.95: **0.5193**
- Weights: `C:\AV\bangladesh_number_plate_recognize\runs\detect\YOLOv8n\weights\best.pt`

## Full ranking (higher mAP50 is better)

| Rank | Model | Precision | Recall | mAP50 | mAP50-95 | Train Time (s) | Best Weights |
|-----:|-------|----------:|-------:|------:|---------:|---------------:|--------------|
| 1 | YOLOv8n | 0.9531 | 0.7752 | 0.8645 | 0.5193 | 234.86 | `runs/detect/YOLOv8n/weights/best.pt` |
| 2 | YOLOv9t | 0.9621 | 0.7873 | 0.8634 | 0.5551 | 305.39 | `runs/detect/YOLOv9t/weights/best.pt` |
| 3 | YOLOv5n | 0.9254 | 0.7694 | 0.8587 | 0.5431 | 224.86 | `runs/detect/YOLOv5n/weights/best.pt` |
| 4 | YOLOv10n | 0.9261 | 0.7776 | 0.8395 | 0.5250 | 269.95 | `runs/detect/YOLOv10n/weights/best.pt` |
| 5 | YOLO11n | 0.7673 | 0.7926 | 0.7405 | 0.4644 | 231.01 | `runs/detect/YOLO11n/weights/best.pt` |

## Key Insights
- **Top mAP@0.50:** `YOLOv8n` leads with 86.45% mAP50.
- **Top Precision & Strict mAP@0.50:0.95:** `YOLOv9t` achieved the highest precision (96.21%) and highest mAP@0.50:0.95 (55.51%), with mAP50 (86.34%) nearly equal to YOLOv8n.
- **Inference Recommendation:** Use `runs/detect/YOLOv8n/weights/best.pt` (or `runs/detect/YOLOv9t/weights/best.pt` if bounding-box precision at higher IoU thresholds is preferred).
