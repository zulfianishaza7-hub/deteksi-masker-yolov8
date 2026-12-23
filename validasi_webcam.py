"""Pilih konfigurasi pada 50 foto validasi dengan satu anotasi per foto."""
from train import ROOT
import csv
import time
import cv2
import torch
from ultralytics import YOLO

def overlap(a, b):
    x,y,X,Y=a
    u,v,U,V=b
    area=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
    return area/((X-x)*(Y-y)+(U-u)*(V-v)-area+1e-9)

def compare():
    torch.set_num_threads(6)
    photos=sorted((ROOT/'dataset/images/val').glob('*'))
    photos=[p for p in photos if p.suffix.lower() in ('.jpg','.png','.jpeg')]
    assert len(photos)==50
    with open(ROOT/'validasi_webcam.csv','w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['model','ukuran','ambang','TP','FP','FN','precision','recall','F1','ms_prediksi'])
        for version in ['yolov8n_3ep','masker_tune']:
            model=YOLO(str(ROOT/'runs'/version/'weights/best.pt'))
            for size in [416,320,352,384,448]:
                def predict(im):
                    return model.predict(im,imgsz=size,device='cpu',conf=0.1,iou=0.45,
                                         agnostic_nms=True,verbose=False)[0].boxes.data.tolist()
                predict(cv2.imread(str(photos[0])))
                results=[]
                elapsed=0
                for p in photos:
                    cls,x,y,w,h=map(float,(ROOT/'dataset/labels/val'/(p.stem+'.txt')).read_text().split())
                    im=cv2.imread(str(p))
                    H,W=im.shape[:2]
                    box=((x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H)
                    t=time.perf_counter()
                    det=predict(im)
                    elapsed+=time.perf_counter()-t
                    results.append([(s,idx==cls and overlap((a,b,c,d),box)>=0.5) for a,b,c,d,s,idx in det])
                for conf in [0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65]:
                    tp=sum(any(ok and s>=conf for s,ok in r) for r in results)
                    pred=sum(s>=conf for r in results for s,ok in r)
                    writer.writerow([version,size,conf,tp,pred-tp,50-tp,round(tp/max(pred,1),4),
                                     tp/50,round(2*tp/(50+pred),4),round(elapsed*20,1)])
                out.flush()
if __name__=='__main__':
    compare()

