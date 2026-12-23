"""Jalankan sekali. Menjalankan lagi akan melanjutkan eksperimen yang terhenti."""
from train import ROOT
import csv, os, sys, time, json, traceback, hashlib, subprocess, msvcrt
from pathlib import Path
from datetime import datetime

os.chdir(ROOT)
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
OUT = ROOT / "runs" / "perbandingan_30"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "dataset"
MODELS = ("yolov8n", "yolov8s")
COMMON = dict(data=str(DATA/"data.yaml"), imgsz=416, device="cpu", workers=0,
              batch=4, plots=True, project=str(OUT), exist_ok=True)

def status(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}   {msg}"
    print(line, flush=True)
    with (OUT/"progres.txt").open("a", encoding="utf8") as f:
        print(line, file=f)

def validate_data():
    seen=set()
    for split,n in [('train',400),('val',50),('test',50)]:
        counts=[0,0]
        paths=[p for p in (DATA/'images'/split).iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg')]
        assert len(paths)==n, split
        for p in paths:
            c,x,y,w,h=(DATA/'labels'/split/(p.stem+'.txt')).read_text().split()
            assert c in ('0','1') and all(0<float(v)<=1 for v in (x,y,w,h)), p
            counts[int(c)]+=1
            digest=hashlib.sha256(p.read_bytes()).digest()
            assert digest not in seen, p
            seen.add(digest)
        assert counts==[n//2,n//2], counts
    status("Data valid. Latih 400, validasi 50, uji 50. Kelas seimbang.")

def train_model(name):
    from ultralytics import YOLO
    folder=OUT/name
    last=folder/'weights/last.pt'
    best=folder/'weights/best.pt'
    metrics=folder/'results.csv'
    def rows():
        if not metrics.exists():return []
        with metrics.open() as f:return list(csv.DictReader(f))
    if not (best.exists() and len(rows())==30):
        resume=last.exists()
        model=YOLO(str(last if resume else ROOT/(name+'.pt')))
        def record(trainer):
            status(f"{name} epoch {trainer.epoch+1}/30 tersimpan.")
        model.add_callback("on_model_save",record)
        model.train(**COMMON, name=name, resume=resume, epochs=30, seed=42,
                    deterministic=True, pretrained=True, cache=False, amp=False,
                    patience=0, optimizer='AdamW', lr0=0.001, save=True)
    assert len(rows())==30 and best.exists(), name
    status(f"{name} selesai 30 epoch.")

def evaluate(name):
    from ultralytics import YOLO
    import cv2
    folder=OUT/name
    model=YOLO(str(folder/'weights/best.pt'))
    result=model.val(**COMMON, name=name+'_uji', split='test', conf=0.001, iou=0.7)
    with (folder/'results.csv').open() as f:
        elapsed=float(list(csv.DictReader(f))[-1]['time'])
    row=dict(model=name,detik_training=elapsed,precision=result.box.mp,
             recall=result.box.mr,mAP50=result.box.map50,mAP50_95=result.box.map)
    for i,cls in model.names.items():
        row['precision_'+cls]=float(result.box.p[i])
        row['recall_'+cls]=float(result.box.r[i])
    def predict(frame):
        model.predict(frame,device='cpu',imgsz=416,conf=0.3,iou=0.45,verbose=False,
                      agnostic_nms=True,save=False,rect=False)
    frames=[cv2.imread(str(p)) for p in sorted((DATA/'images/test').glob('*')) if p.suffix.lower() in ('.jpg','.png','.jpeg')]
    for image in frames[:5]:predict(image)
    start=time.perf_counter()
    for image in frames:predict(image)
    row['FPS_prediksi_batch1']=len(frames)/(time.perf_counter()-start)
    (folder/'uji.json').write_text(json.dumps({k:round(float(v),5) if k!='model' else v for k,v in row.items()},indent=2))
    status(f"{name} evaluasi selesai.")

def main():
    with (OUT/'run.lock').open('a+b') as lock:
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            print('Eksperimen sudah berjalan. Buka progres.txt.')
            return
        try:
            validate_data()
            for mode in ('train','test'):
                for name in MODELS:
                    status(f"Memeriksa {mode} {name}")
                    with (OUT/f"{name}_{mode}.log").open('a',encoding='utf8') as log:
                        subprocess.run([sys.executable,'-u',__file__,mode,name],
                                       stdout=log,stderr=subprocess.STDOUT,check=True)
            rows=[json.loads((OUT/m/'uji.json').read_text()) for m in MODELS]
            with (OUT/'perbandingan.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            status("SELESAI. Buka perbandingan.csv dan folder masing-masing model.")
        except Exception as exc:
            status(f"TERHENTI: {exc}. Periksa log terkait sebelum melanjutkan.")
            raise

if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:
        import torch
        torch.set_num_threads(6)
        (train_model if sys.argv[1]=='train' else evaluate)(sys.argv[2])
