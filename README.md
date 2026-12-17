# Smart Bank Sampah — Klasifikasi Citra Sampah Berbasis CNN (MobileNetV2)

Proyek Ujian Akhir Semester (UAS) Mata Kuliah Kecerdasan Buatan Tahun Akademik 2026/2027.

## Anggota Kelompok
- **Mochammad Jayraka Ilham Saputra** — NIM: `243107030126`
- **Zahra Aurelia Indrasswary** — NIM: `243107030023`

---

## Deskripsi & Inovasi Proyek
**Smart Bank Sampah** adalah aplikasi web berbasis Flask yang mengklasifikasikan citra sampah ke dalam **12 kategori** menggunakan model Convolutional Neural Network (**MobileNetV2** *transfer learning*).

### Permasalahan yang Diselesaikan
Masyarakat sering kesulitan memilah sampah sesuai jenisnya dan tidak mengetahui nilai ekonomis maupun cara penanganan yang tepat untuk tiap jenis sampah.

### Perbedaan dengan Solusi Sejenis (Nilai Inovasi)
Tidak hanya menampilkan label prediksi jenis sampah, sistem ini langsung menghubungkan hasil klasifikasi dengan konteks **Bank Sampah**:
- Menampilkan **kategori pengelolaan** (Organik, Daur Ulang, Reuse/Tekstil, Limbah B3).
- Memberikan **estimasi tarif harga (Rp/kg)** untuk jenis sampah yang bernilai jual.
- Memberikan **saran pemilahan & penanganan** yang spesifik untuk setiap kelas sampah.

### Keterbatasan & Rencana Pengembangan
- **Keterbatasan:** Model memprediksi satu objek dominan per gambar (klasifikasi citra tunggal, bukan deteksi multi-objek), dan tarif Rp/kg masih bersifat ilustratif (statis di kode).
- **Rencana Pengembangan:** Integrasi kamera langsung (*real-time*), deteksi multi-objek (YOLO), manajemen saldo nasabah Bank Sampah berbasis database, serta pembaruan harga pengepul secara dinamis.

---

## Sumber & Karakteristik Dataset
- **Sumber Dataset:** [Garbage Classification (12 classes) — Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)
- **Total Data:** **15.515 citra** dalam **12 kelas** sampah:
  - `battery` (945), `biological` (985), `brown-glass` (607), `cardboard` (891), `clothes` (5.325), `green-glass` (629), `metal` (769), `paper` (1.050), `plastic` (865), `shoes` (1.977), `trash` (697), `white-glass` (775).
- **Pembagian Data (`1_split_data.py`, seed `42`):**
  - **Train (70%):** 10.854 citra
  - **Validation (15%):** 2.321 citra
  - **Test (15%):** 2.340 citra

---

## Metodologi & Arsitektur Model
1. **Preprocessing & Augmentasi (`2_train_model.py`):**
   - Resize citra ke `224 x 224` piksel dan normalisasi menggunakan `mobilenet_v2.preprocess_input`.
   - Augmentasi data latih: `RandomFlip("horizontal")`, `RandomRotation(0.1)`, `RandomZoom(0.12)`, dan `RandomContrast(0.1)`.
   - Penanganan ketidakseimbangan kelas menggunakan `class_weight`.
2. **Model:** Transfer learning **MobileNetV2**.

---

## Hasil Evaluasi
Evaluasi dilakukan pada **2.340 data uji** (hasil lengkap tersimpan di folder `hasil_evaluasi/`):
- **Test Accuracy:** `95.34%` (`0.9534`)
- **Test Loss:** `0.1523`
- **Macro Avg:** Precision `0.9379` | Recall `0.9400` | F1-Score `0.9382`
- **Weighted Avg:** Precision `0.9548` | Recall `0.9534` | F1-Score `0.9536`

Artefak evaluasi yang tersedia di `hasil_evaluasi/`:
- `classification_report.txt`
- `confusion_matrix.png`
- `kurva_training.png`
- `contoh_benar_salah.png`

---

## Struktur Proyek
```text
SmartBankSampah/
├── 1_split_data.py           # Skrip pembagian dataset (70/15/15)
├── 2_train_model.py          # Skrip training & evaluasi MobileNetV2
├── APP.PY                    # Server web Flask untuk inferensi & Bank Sampah
├── requirements.txt          # Daftar dependensi Python
├── model/
│   ├── smartbanksampah_mobilenetv2.keras
│   └── class_names.json
├── hasil_evaluasi/           # Grafik kurva, confusion matrix, & laporan
└── templates/
    └── index.html            # Antarmuka web unggah gambar & hasil prediksi
```

---

## Cara Menjalankan Proyek

1. **Buat & aktifkan virtual environment, lalu install dependensi:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **(Opsional — jika ingin melatih ulang model dari awal):**
   Letakkan folder dataset `garbage_classification/` di direktori utama, lalu jalankan:
   ```powershell
   python 1_split_data.py
   python 2_train_model.py
   ```

3. **Jalankan aplikasi web Flask:**
   ```powershell
   python APP.PY
   ```
   Buka browser dan akses `http://127.0.0.1:5000`.
