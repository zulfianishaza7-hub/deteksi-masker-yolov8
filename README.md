# Deteksi penggunaan masker pada webcam
Proyek Pembelajaran Mesin Lanjut membandingkan YOLOv8n dan YOLOv8s untuk dua kelas wajah. Dataset terdiri atas 400 citra latih, 50 validasi, dan 50 uji. Ringkasan hasil kedua model tersedia di runs/perbandingan_30/perbandingan.csv.

## Menjalankan proyek di Windows
Gunakan lingkungan Python proyek dan jalankan perintah dari folder ini. Dependensi tercatat di requirements.txt. Salin dataset kelompok ke dataset/images dan dataset/labels dengan subfolder train, val, dan test. Letakkan bobot awal yolov8n.pt dan yolov8s.pt di folder proyek.

- Bandingkan kedua model selama 30 epoch dengan perintah python eksperimen.py.
- Jalankan demo dengan python webcam.py. Demo memakai runs/perbandingan_30/yolov8n/weights/best.pt.
- Jalankan pengujian terpandu dengan python uji_webcam.py.

Foto wajah, cuplikan webcam, dan bobot model disimpan terpisah dari repositori.

## Kontribusi kelompok
Setiap anggota membuat branch dari main, mengerjakan dan memeriksa perubahan sendiri, lalu membuka pull request dari akun masing-masing. Cantumkan tautan commit atau pull request pada lembar kontribusi. Porsi sepertiga mengacu pada beban pekerjaan, bukan jumlah commit.
