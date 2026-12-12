# Industry Task 1 — Traffic Sign Detection (GTSDB, YOLOv8)

## Run order
```bash
pip install -r requirements.txt
python prepare_data.py --src <gtsdb_dir> --out datasets/gtsdb --mode 43   # or --mode 4
python train.py --model yolov8s.pt --imgsz 1280          # use a GPU (Colab/Kaggle T4 is fine)
python evaluate.py --weights runs/detect/gtsdb_v8s/weights/best.pt
python webcam_onnx.py --weights runs/detect/gtsdb_v8s/weights/best.onnx --conf 0.5
```

## Report checklist (what a senior reviewer looks for)
1. **Problem framing** – small-object detection; signs ≈ 0.1–1 % of frame area.
2. **Data** – 900 frames, 43 classes, heavy imbalance; split by image, fixed seed.
3. **Experiments table** – model (n/s/m) × imgsz (640/960/1280) × classes (43 vs 4):
   mAP@50, mAP@50-95, per-stage ms, FPS (GPU fp16, CPU, ONNX CPU).
4. **Speed/accuracy Pareto plot** – pick a model for a stated latency budget (e.g. 30 FPS).
5. **Error analysis** – per-class AP, confusion matrix, failure crops (night, blur, occlusion, rare classes).
6. **Deployment** – ONNX export, confidence-threshold sweep (precision/recall vs. threshold).
7. **Limitations** – single country, tiny dataset, no temporal tracking, no weather diversity.
