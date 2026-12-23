"""Penyaring setelah inferensi. Tidak menambah kelas pada model masker."""
import cv2
import numpy as np


def phone_overlap(box, phones):
    """Bagian tengah hidung hingga dagu yang tertutup kotak ponsel."""
    x, y, r, b = box[:4]
    w, h = r-x, b-y
    l, t, r, b = x+.18*w, y+.44*h, x+.82*w, y+.92*h
    for a, c, d, e in phones:
        overlap = max(0, min(d,r)-max(a,l))*max(0, min(e,b)-max(c,t))
        if overlap > 0.22*(r-l)*(b-t):
            return True
    return False


def fabric_continues(frame, box):
    """Petunjuk lemah bila warna kain menyambung dari mulut ke bawah dagu."""
    x,y,r,b = box[:4]
    w,h = r-x,b-y
    if min(w,h)<55 or b+.27*h>frame.shape[0]:
        return False
    crop = frame[int(y+.65*h):int(b+.27*h), int(x+.22*w):int(r-.22*w)]
    lab = cv2.cvtColor(cv2.resize(crop,(40,48),interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2LAB).astype(np.float32)
    bands = np.median(lab.reshape(6,8,4,10,3),axis=(1,3))
    diff = np.abs(bands-bands[0])
    same = (diff[:,:,0]<30) & (np.linalg.norm(diff[:,:,1:],axis=2)<10)
    return np.count_nonzero(same.all(axis=0))>=3


class Guard:
    def __init__(self, detector):
        self.detector = detector
        self.phones = []
        self.ttl = 0

    def update(self, frame, boxes):
        self.ttl -= 1
        if not boxes:
            self.ttl = 0
            self.phones = []
        elif self.ttl <= 0:
            result = self.detector.predict(frame,device="cpu",imgsz=416,classes=[67],
                                           conf=0.35,verbose=False)[0]
            self.phones = result.boxes.xyxy.tolist()
            self.ttl = 3 if self.phones else 2

    def uncertain(self, frame, box, cls):
        if phone_overlap(box, self.phones):
            return True
        return cls == "with_mask" and (box[4] < 0.55 or fabric_continues(frame,box))
