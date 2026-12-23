from pathlib import Path
import os
import time
import argparse
ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".ultralytics")
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["YOLO_OFFLINE"] = "true"

if __name__ == "__main__":
    import torch
    from ultralytics import YOLO
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(6)
    model = YOLO(str(ROOT / "yolov8n.pt"))
    start = time.perf_counter()
    model.train(data=str(ROOT / "dataset" / "data.yaml"), device="cpu",
                epochs=args.epochs, imgsz=416, batch=4, workers=0,
                project=str(ROOT / "runs"), name=f"yolov8n_{args.epochs}ep",
                seed=42, cache=False, plots=True, amp=False)
    print("Waktu total (detik)", round(time.perf_counter()-start,1))
