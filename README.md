# 🩺 Sistem Deteksi Dini Hipertensi Menggunakan Deep Neural Network (DNN)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://deteksi-hipertensi.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![Akurasi](https://img.shields.io/badge/Test%20Accuracy-88.37%25-0F766E)](#hasil-evaluasi-kinerja)
[![F1 Score](https://img.shields.io/badge/F1--Score%20Hipertensi-93%25-1D4ED8)](#hasil-evaluasi-kinerja)

> 👉 **Coba Langsung Aplikasi Web (Live Demo):** [deteksi-hipertensi.streamlit.app](https://deteksi-hipertensi.streamlit.app/)

---

## 💡 Ringkasan Singkat (Bahasa Mudah untuk Orang Awam)

Hipertensi (tekanan darah tinggi) sering tidak menimbulkan gejala hingga memicu stroke atau penyakit jantung. Aplikasi ini membantu kader kesehatan **Posyandu Desa Tebas, Kab. Pasuruan** melakukan **skrining risiko hipertensi dalam hitungan detik** cukup dari 7 data pemeriksaan dasar: *jenis kelamin, umur, berat badan, tinggi badan, lingkar perut, tekanan darah atas (sistolik), dan bawah (diastolik)*.

- **Diambil dari data nyata:** 214 warga usia dewasa (18–60 tahun).
- **Ketepatan deteksi:** **88,37%** secara keseluruhan, dan mampu menangkap **9 dari 10 (91%)** warga yang benar-benar berisiko hipertensi (*Precision 94%, F1-Score 93%*).
- **Bisa dipakai langsung lewat HP/laptop:** Tanpa perlu instalasi lewat tautan Streamlit Cloud di atas.

*(Catatan medis: Aplikasi ini adalah alat bantu skrining awal untuk penelitian skripsi, bukan pengganti diagnosis resmi dokter).*

---

## 📖 Latar Belakang Penelitian

Repositori ini berisi implementasi kode untuk penelitian skripsi berjudul **"Deteksi Dini Hipertensi Pada Usia Dewasa Menggunakan Deep Neural Network (DNN) dari Data Skrining Kesehatan"** di Universitas Merdeka Pasuruan. Sistem menggunakan antarmuka web interaktif berbasis **Streamlit** yang memungkinkan unggah dataset, pelatihan/evaluasi model, dan prediksi pasien secara *real-time*.

## 📊 Dataset Penelitian

- **Sumber Data:** Posyandu Desa Tebas, Kecamatan Gondangwetan, Kabupaten Pasuruan.
- **Jumlah Data:** 214 pasien usia dewasa (18–60 tahun), dibagi *stratified* 80:20 (171 data latih, 43 data uji).
- **Distribusi Kelas:** 167 Hipertensi dan 47 Normal.
- **7 Fitur Input:** Jenis Kelamin, Umur, Berat Badan (BB), Tinggi Badan (TB), Lingkar Perut (LP), Tekanan Darah Sistolik, dan Tekanan Darah Diastolik.
- **Target Klasifikasi:** Biner (`0 = Hipertensi`, `1 = Normal`).

## 🧠 Arsitektur Model (TensorFlow / Keras DNN)

- **Pra-pemrosesan:** Pembersihan nilai hilang otomatis, *Label Encoding*, dan normalisasi `StandardScaler`.
- **Arsitektur Jaringan:** `Input (7)` → `Dense(64, ReLU) + Dropout(0.2)` → `Dense(32, ReLU) + Dropout(0.2)` → `Dense(16, ReLU)` → `Output(1, Sigmoid)`.
- **Pelatihan:** Optimizer `Adam`, *loss* `Binary Crossentropy`, dan `EarlyStopping(patience=10)` untuk mencegah *overfitting*.

## 📈 Hasil Evaluasi Kinerja

Pengujian pada 20% data uji terpisah (43 pasien):

| Metrik Evaluasi | Nilai | Arti Sederhana |
| :--- | :---: | :--- |
| **Test Accuracy** | **88,37%** | Hampir 9 dari 10 prediksi status pasien tepat |
| **Precision (Hipertensi)** | **94%** | Jika sistem memberi tanda risiko hipertensi, 94% benar |
| **Recall (Hipertensi)** | **91%** | Lebih dari 9 dari 10 penderita hipertensi berhasil terdeteksi |
| **F1-Score (Hipertensi)** | **93%** | Keseimbangan tinggi antara ketepatan dan daya tangkap risiko |

---

## 🚀 Cara Menjalankan di Komputer Lokal

```bash
# 1. Clone repositori
git clone https://github.com/dawooodd/deteksi-hipertensi.git
cd deteksi-hipertensi

# 2. Buat dan aktifkan virtual environment
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# Mac/Linux: source .venv/bin/activate

# 3. Pasang dependensi & jalankan Streamlit
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser pada `http://localhost:8501`.

## 📂 Struktur Direktori

```text
deteksi-hipertensi/
├── app.py                  # Aplikasi utama Streamlit & model Deep Neural Network
├── data_hipertensi.xlsx    # Dataset skrining kesehatan Posyandu Desa Tebas
├── requirements.txt        # Daftar pustaka Python untuk deployment
└── README.md               # Dokumentasi proyek
```

---

*Program Studi Teknik Informatika · Fakultas Teknologi Informasi · Universitas Merdeka Pasuruan*
