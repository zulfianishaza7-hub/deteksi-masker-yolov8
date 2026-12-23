"""Fine-tuning dari model 3 epoch. Tidak menimpa bobot semula."""
from train import ROOT
if __name__ == "__main__":
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(6)
    model = YOLO(str(ROOT / "runs/yolov8n_3ep/weights/best.pt"))
    model.train(data=str(ROOT / "dataset/data.yaml"), device="cpu",
                epochs=5, imgsz=320, batch=8, workers=0, freeze=10,
                project=str(ROOT / "runs"), name="masker_tune",
                optimizer="AdamW", lr0=0.0005, lrf=0.1, warmup_epochs=0.5,
                mosaic=0.25, close_mosaic=2, scale=0.3, degrees=7,
                hsv_v=0.45, seed=42, cache=False, plots=True, amp=False)
