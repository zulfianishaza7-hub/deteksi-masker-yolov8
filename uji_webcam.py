"""Uji terpandu. Satu percobaan berlangsung lima detik."""
import csv
from datetime import datetime
from time import perf_counter
import cv2
from webcam import ROOT, main

SCENARIOS = [
    ("Masker - terang", ["with_mask"]), ("Tanpa masker - terang", ["without_mask"]),
    ("Masker - redup", ["with_mask"]), ("Tanpa masker - redup", ["without_mask"]),
    ("Masker - menoleh kiri", ["with_mask"]), ("Masker - menoleh kanan", ["with_mask"]),
    ("Tanpa masker - 0.5 meter", ["without_mask"]), ("Tanpa masker - 2 meter", ["without_mask"]),
    ("Wajah ditutup HP", []), ("Wajah ditutup baju", []),
    ("Dua orang - satu pakai masker", ["with_mask", "without_mask"])]


def append_csv(path, columns, values):
    fresh = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if fresh:
            writer.writerow(columns)
        writer.writerow(values)


class Trial:
    def __init__(self):
        self.folder = ROOT/"hasil_uji_webcam"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.folder.mkdir(parents=True)
        self.index = self.attempt = 0
        self.start = None
        self.note = ""

    def key(self, key):
        if self.start is not None:
            return
        if key in (ord("n"), ord("p")):
            self.index = (self.index + (1 if key == ord("n") else -1)) % len(SCENARIOS)
        elif key == 32:
            self.attempt += 1
            self.start = perf_counter()
            self.frames = self.matches = 0
            self.saved = False
            self.note = ""

    def frame(self, frame, boxes, flags, names, fps):
        title, expected = SCENARIOS[self.index]
        message = "SPASI mulai  |  N/P pilih  |  Q keluar"
        if self.start is not None:
            elapsed = perf_counter()-self.start
            self.frames += 1
            labels = ["tidak_yakin" if flag else names[int(box[5])] for box,flag in zip(boxes, flags)]
            match = (sorted(labels)==sorted(expected) if expected else
                     all(label=="tidak_yakin" for label in labels))
            self.matches += int(match)
            message = f"Merekam {min(elapsed,5):.1f}/5 s"
            for j in range(max(1,len(boxes))):
                box = boxes[j] if boxes else None
                append_csv(self.folder/"deteksi.csv",
                           ["uji","skenario","frame","detik","fps","kelas_model","confidence","tampilan","x1","y1","x2","y2"],
                           [self.attempt,title,self.frames,round(elapsed,3),round(fps,2),
                            names[int(box[5])] if box else "",round(box[4],4) if box else "",
                            labels[j] if box else "tanpa_deteksi",*(map(int,box[:4]) if box else [""]*4)])
        cv2.rectangle(frame,(0,frame.shape[0]-58),(frame.shape[1],frame.shape[0]),(30,30,30),-1)
        for i,line in enumerate([f"{self.index+1}/{len(SCENARIOS)}  {title}",message+"  "+self.note]):
            cv2.putText(frame,line,(8,frame.shape[0]-35+24*i),0,.53,(255,255,255),1,cv2.LINE_AA)
        if self.start is None:
            return
        filename=f"uji_{self.attempt:03}.jpg"
        if elapsed >= 2.5 and not self.saved:
            if not cv2.imwrite(str(self.folder/filename),frame):
                raise IOError("Gagal menyimpan gambar bukti")
            self.saved=True
        if elapsed>=5:
            append_csv(self.folder/"ringkasan.csv",
                       ["uji","skenario","frame","frame_sesuai","persen_sesuai","fps_rata","bukti"],
                       [self.attempt,title,self.frames,self.matches,round(100*self.matches/self.frames,1),
                        round(self.frames/elapsed,2),filename])
            self.start=None
            self.note="Tersimpan"
            self.index=(self.index+1)%len(SCENARIOS)


if __name__=="__main__":
    main(Trial())
