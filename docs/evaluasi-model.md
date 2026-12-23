# Evaluasi YOLOv8n dan YOLOv8s

Kedua model dilatih selama 30 epoch dan diuji pada 50 citra publik yang sama. Hasil berikut diringkas dari runs/perbandingan_30/perbandingan.csv. FPS diukur pada CPU laptop dengan memproses satu citra setiap kali dari memori.

| Model | Presisi | Recall | mAP@0,5 | mAP@0,5:0,95 | FPS inferensi |
|---|---:|---:|---:|---:|---:|
| YOLOv8n | 91,38% | 86,00% | 94,14% | 69,55% | 40,32 |
| YOLOv8s | 94,69% | 84,72% | 94,48% | 71,70% | 17,43 |

Kedua model melampaui target mAP@0,5 sebesar 90%. YOLOv8s memperoleh mAP lebih tinggi, terutama ketika posisi kotak dinilai pada ambang yang lebih ketat. YOLOv8n dipilih untuk webcam karena inferensinya sekitar 2,31 kali lebih cepat, sementara selisih mAP@0,5 hanya sekitar 0,33 poin persentase berdasarkan angka sebelum pembulatan.

Pengukuran FPS ini hanya mencakup pemrosesan citra yang sudah tersedia di memori. Target aplikasi sebesar 10 FPS per skenario dinilai terpisah menggunakan log webcam.
