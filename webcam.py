"""Demo webcam lokal. Tekan Q atau Esc untuk menutup."""
import os
from pathlib import Path
from time import perf_counter
from collections import deque

ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".ultralytics")
os.environ["YOLO_OFFLINE"] = "true"
os.environ["OMP_NUM_THREADS"] = "6"

import cv2
from cv2_enumerate_cameras import enumerate_cameras
import torch
from ultralytics import YOLO
from filter_masker import Guard

WEIGHTS = ROOT / "runs/perbandingan_30/yolov8n/weights/best.pt"
TITLE = "Deteksi Masker | YOLOv8n - 30 epoch"
LABELS = {"with_mask": ("Pakai masker", (90, 220, 105)),
          "without_mask": ("Tanpa masker", (65, 105, 255))}
CONFIDENCE = 0.30
IMAGE_SIZE = 416


def main(trial=None):
    torch.set_num_threads(6)
    model = YOLO(str(WEIGHTS))
    if set(model.names.values()) != set(LABELS):
        raise ValueError(f"Kelas model berbeda: {model.names}")
    guard = Guard(YOLO(str(ROOT / "yolov8n.pt")))
    if guard.detector.names.get(67) != "cell phone":
        raise ValueError("Bobot pemeriksa HP tidak sesuai.")
    # Pemanasan model sebelum kamera aktif.
    import numpy as np
    model.predict(np.zeros((480,640,3), dtype=np.uint8), device="cpu", imgsz=IMAGE_SIZE, verbose=False)
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        device = next((c for c in enumerate_cameras(backend)
                       if c.name == "USB2.0 HD UVC WebCam"), None)
        if device is None:
            continue
        cam = cv2.VideoCapture(device.index, backend)
        if cam.isOpened():
            cam.set(cv2.CAP_PROP_FPS, 30)
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            for _ in range(10):
                ok, sample = cam.read()
                if ok and sample.std() > 2:
                    break
            else:
                cam.release()
                continue
            print(f"Kamera aktif: {device.name} (indeks {device.index})", flush=True)
            break
        cam.release()
    else:
        raise RuntimeError("Webcam tidak tersedia. Tutup aplikasi kamera lain dan cek izin kamera.")
    try:
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TITLE, 800, 600)
        times = deque(maxlen=20)
        count = 0
        while True:
            ok, frame = cam.read()
            if not ok:
                raise RuntimeError("Koneksi webcam terputus.")
            frame = cv2.flip(frame, 1)
            result = model.predict(frame, device="cpu", imgsz=IMAGE_SIZE, conf=CONFIDENCE,
                                   iou=0.45, agnostic_nms=True, verbose=False)[0]
            boxes = result.boxes.data.tolist()
            guard.update(frame, boxes)
            uncertain = [guard.uncertain(frame, box, result.names[int(box[5])]) for box in boxes]
            if not boxes:
                cv2.putText(frame, "Belum terdeteksi", (12, 60), 0, 0.6, (225,225,225), 2, cv2.LINE_AA)
            for (x1, y1, x2, y2, score, idx), blocked in zip(boxes, uncertain):
                name, color = LABELS[result.names[int(idx)]]
                if blocked:
                    color = (35, 204, 255)
                x, y = int(x1), int(y1)
                cv2.rectangle(frame, (x, y), (int(x2), int(y2)), color, 2)
                label = "Tidak yakin" if blocked else f"{name}  {score:.0%}"
                w = cv2.getTextSize(label, 0, 0.55, 2)[0][0] + 14
                left = min(x, frame.shape[1]-w)
                top = max(35, y-27)
                cv2.rectangle(frame, (left, top), (left+w, top+26), color, -1)
                cv2.putText(frame, label, (left+6, top+19), 0, 0.55, (16,20,24), 2, cv2.LINE_AA)
            count += 1
            times.append(perf_counter())
            fps = (len(times)-1) / max(times[-1]-times[0], 0.0001)
            cv2.rectangle(frame, (0,0), (frame.shape[1],33), (33,26,20), -1)
            cv2.putText(frame, f"YOLOv8n   |   {fps:.1f} FPS   |   Q / Esc untuk keluar",
                        (12,23), 0, 0.57, (245,245,245), 1, cv2.LINE_AA)
            if trial is not None:
                trial.frame(frame, boxes, uncertain, result.names, fps)
            cv2.imshow(TITLE, frame)
            if count == 10 or count % 100 == 0:
                print(f"Webcam aktif | {count} frame | {fps:.1f} FPS", flush=True)
            key = cv2.waitKey(1) & 255
            if trial is not None:
                trial.key(key)
            if key in (27, 81, 113) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
