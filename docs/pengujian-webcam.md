# Pengujian webcam

YOLOv8n diuji dalam 11 skenario pada sesi 20261223_021055_597953. Dalam sesi ini, 380 dari 483 bingkai (78,7%) memenuhi kriteria skenarionya. Angka ini mengukur kesesuaian keluaran aplikasi selama satu sesi. Bingkai berurutan dapat menampilkan wajah dan pose yang hampir sama.

| Skenario | Keluaran yang diharapkan | Bingkai sesuai | FPS rata-rata |
|---|---|---:|---:|
| Tanpa masker pada 0,5 m | Tanpa masker | 75/75 | 14,92 |
| Tanpa masker pada 2 m | Tanpa masker | 4/66 | 13,10 |
| Bagian bawah wajah tertutup HP | Aplikasi menahan keputusan kelas | 38/38 | 7,49 |
| Bagian bawah wajah tertutup baju | Aplikasi menahan keputusan kelas | 0/38 | 7,56 |

Pada jarak 2 m, kecepatan sudah melampaui 10 FPS, tetapi keluaran hanya sesuai pada empat bingkai. Saat HP menutupi wajah, aplikasi menampilkan “Tidak yakin” pada seluruh 38 bingkai. Saat wajah ditutup baju, aplikasi justru menampilkan “Tanpa masker” pada seluruh 38 bingkai. “Tidak yakin” merupakan status aplikasi untuk menahan keputusan. Model tetap memiliki dua kelas.

Dari 11 skenario, hanya dua percobaan jarak yang mencapai target rata-rata 10 FPS. Laju aplikasi berkisar antara 7,49 dan 14,92 FPS. Sumber pemeriksaan adalah ringkasan.csv dan deteksi.csv di folder hasil_uji_webcam/20261223_021055_597953 pada laptop proyek.
