# Sistem Prediksi Risiko Diabetes Berbasis Random Forest Classifier dengan Analisis Faktor Klinis

**Pengembang:** Satria Puja Asmara Abadi  
**Mata Kuliah:** Sistem Cerdas (Proyek Akhir / UAS)
**Live Website:** https://satriapuja.pythonanywhere.com/

## Masalah yang diselesaikan
Diabetes merupakan penyakit kronis yang sering kali terlambat terdeteksi karena gejala awalnya tidak selalu disadari oleh pasien. Aplikasi berbasis web ini dibangun untuk membantu melakukan skrining awal risiko diabetes secara cepat berdasarkan 8 parameter klinis pasien, lengkap dengan tingkat keyakinan model, grafik faktor klinis yang paling berpengaruh, serta pencatatan riwayat pemeriksaan pasien.

## Dataset
* **Nama Dataset:** Pima Indians Diabetes Database
* **Sumber:** Kaggle (`https://www.kaggle.com/datasets/mragpavank/diabetes`)
* **Lisensi:** CC0: Public Domain (Open Dataset)
* **Jumlah data:** 768 baris data rekam medis pasien dengan 8 fitur input numerik (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`) dan 1 variabel target biner (`Outcome`).

## Metode
Aplikasi ini menerapkan teknik **Machine Learning (Supervised Learning — Klasifikasi)** menggunakan algoritma **Random Forest Classifier** (100 pohon keputusan, `random_state=42`) yang diintegrasikan ke dalam kerangka kerja web **Django** dan database **SQLite**:
1. **Preprocessing Data:** Nilai `0` yang tidak wajar secara medis pada kolom `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, dan `BMI` diganti (*imputation*) menggunakan nilai **median** dari masing-masing kolom.
2. **Pembagian Data (Train/Test Split):** Dataset dibagi menjadi **80% data latih** (614 sampel) dan **20% data uji** (154 sampel) menggunakan metode *stratified split* agar proporsi kelas tetap seimbang.
3. **Deployment & Penyimpanan Riwayat:** Model terlatih beserta nilai median *preprocessing* disimpan ke dalam file `model_diabetes.pkl`, dimuat oleh `prediksi/views.py` untuk melakukan prediksi *real-time*, menampilkan bobot pengaruh fitur (*Feature Importance*), serta menyimpan riwayat pemeriksaan ke database `db.sqlite3`.

## Hasil & evaluasi
Berdasarkan pengujian pada **20% data uji (154 sampel)**, model Random Forest menghasilkan performa berikut:
* **Tingkat Akurasi (Accuracy):** 77,92%
* **Skor Keseimbangan (F1-Score):** 65,31%

**Ringkasan Ketepatan Tebakan (154 Data Uji):**

| Kondisi Asli \ Tebakan Model | Ditebak Negatif | Ditebak Positif |
| :--- | :---: | :---: |
| **Pasien Asli Negatif** | **88 Tepat** | **12 Meleset** |
| **Pasien Asli Positif** | **22 Meleset** | **32 Tepat** |

**Verifikasi Fungsional Aplikasi Web (Black-Box Testing):**
* **Skenario Contoh Pasien Sehat:** Input glukosa `89 mg/dL`, BMI `28.1`, usia `21` tahun menghasilkan status **NEGATIF (Tidak Terindikasi Diabetes)** dengan tingkat keyakinan **96,0%** dan tersimpan ke riwayat SQLite.
* **Skenario Contoh Pasien Berisiko:** Input glukosa `168 mg/dL`, insulin `190`, BMI `36.5`, usia `50` tahun menghasilkan status **POSITIF (Berisiko Diabetes)** dengan tingkat keyakinan **85,0%** dan tersimpan ke riwayat SQLite.

## Cara menjalankan
1. Pastikan Python (versi 3.10 ke atas) sudah terpasang, lalu buka terminal pada direktori utama proyek (`UAS_Satria Puja Asmara Abadi`).
2. Pasang pustaka yang dibutuhkan:
   ```bash
   pip install django pandas scikit-learn