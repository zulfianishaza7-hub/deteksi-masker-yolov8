# Dataset deteksi masker

Dataset berisi 500 foto. Setiap foto memiliki satu kotak wajah. Label 0 (with_mask) digunakan ketika masker menutupi hidung dan mulut. Label 1 (without_mask) digunakan untuk wajah tanpa masker dengan hidung dan mulut terlihat. Jilbab yang hanya menutupi rambut tetap masuk kelas tanpa masker jika hidung dan mulut terlihat.

| Bagian | Bermasker | Tanpa masker | Total |
|---|---:|---:|---:|
| Latih | 200 | 200 | 400 |
| Validasi | 25 | 25 | 50 |
| Uji | 25 | 25 | 50 |

Sebanyak 150 foto berasal dari pengambilan gambar oleh kelompok, masing-masing 75 per kelas. Seluruh foto primer masuk bagian latih agar gambar dari sesi yang sama tidak tersebar ke bagian uji. Dengan pembagian ini, hasil evaluasi pada 50 foto uji hanya menggambarkan kinerja pada foto publik.

Dari 211 foto Face Mask Detection di Kaggle, 175 berisi wajah bermasker dan 36 berisi wajah tanpa masker. Foto dengan label pemakaian masker yang keliru dikeluarkan. Anotasi kotak diubah dari Pascal VOC ke YOLO. Pengunggah mencantumkan CC0 1.0. [Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)

Sebanyak 139 foto lainnya berasal dari Open Images. Anotasi asli menunjukkan lokasi wajah. Label tanpa masker ditambahkan setelah pemeriksaan visual. Metadata foto yang dipilih mencantumkan CC BY 2.0 dan anotasi kotak dari Google menggunakan CC BY 4.0. Atribusi per foto tersimpan dalam dataset/sumber_foto.csv. [Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html)
