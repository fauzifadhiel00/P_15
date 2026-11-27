# Sistem Rekomendasi Tanaman Pertanian Berdasarkan Kondisi Tanah dan Iklim Menggunakan Algoritma Random Forest

**Identitas Proyek:**
- **Penyusun:** Fadhiel Fauzi Firoos
- **Keperluan:** UAS Mata Kuliah Kecerdasan Buatan / Sistem Cerdas
- **Nama Aplikasi:** AgroRekomendasi (berbasis Django & scikit-learn)

---

## 1. Latar Belakang & Masalah yang Diselesaikan

Pemilihan komoditas tanaman pertanian yang tidak sesuai dengan profil nutrisi tanah dan kondisi iklim mikro berisiko menurunkan produktivitas panen, memboroskan pupuk, dan meningkatkan kegagalan tanam. Di lapangan, keputusan pemilihan komoditas sering kali masih mengandalkan intuisi tanpa mempertimbangkan kombinasi tujuh parameter agroklimat secara simultan.

Untuk menjembatani kesenjangan antara pemodelan *Machine Learning* dan kemudahan penggunaan bagi pengguna awam maupun penyuluh pertanian, aplikasi ini menerapkan pola antarmuka **Progressive Disclosure**:

1. **Pilihan Kategori Bahasa Sehari-hari (Pengguna Awam):** Pengguna dapat memilih kondisi lahan secara kualitatif (misalnya tingkat kesuburan *Rendah/Sedang/Tinggi*, suhu *Sejuk/Hangat/Panas*, kelembapan, pH, dan musim/curah hujan) yang otomatis disinkronkan ke nilai numerik representatif oleh JavaScript.
2. **Preset Profil Lahan:** Tersedia tiga tombol preset (*Profil Lahan Padi*, *Profil Lahan Jagung*, dan *Profil Lahan Kacang Hijau*) yang nilainya diambil langsung dari statistik median aktual pada `ml_engine/artifacts/evaluation_report.json`.
3. **Panel Lipat Angka Detail (Penyuluh / Penguji Lab):** Input numerik presisi untuk 7 parameter (`N`, `P`, `K`, `suhu`, `kelembapan`, `ph`, `curah_hujan`) tersembunyi di dalam *accordion* (`#advancedNumericAccordion`) agar tampilan awal tetap ringkas namun tetap mendukung pengujian data laboratorium.

---

## 2. Dataset & Fitur Input

Model dilatih menggunakan dataset publik **Kaggle Crop Recommendation Dataset** yang tersimpan di `dataset/Crop_recommendation.csv`.

- **Jumlah Data:** 2.200 baris sampel yang seimbang (*balanced*) untuk **22 kelas komoditas** (masing-masing komoditas berjumlah tepat 100 sampel).
- **Daftar 22 Komoditas:** Apel (`apple`), Pisang (`banana`), Kacang Urad (`blackgram`), Kacang Arab (`chickpea`), Kelapa (`coconut`), Kopi (`coffee`), Kapas (`cotton`), Anggur (`grapes`), Rami / Goni (`jute`), Kacang Merah (`kidneybeans`), Kacang Lentil (`lentil`), Jagung (`maize`), Mangga (`mango`), Kacang Ngengat (`mothbeans`), Kacang Hijau (`mungbean`), Melon (`muskmelon`), Jeruk (`orange`), Pepaya (`papaya`), Kacang Gude (`pigeonpeas`), Delima (`pomegranate`), Padi (`rice`), dan Semangka (`watermelon`).

### Penjelasan 7 Fitur Agroklimat

| Fitur | Nama Kolom Dataset | Rentang Validasi Form | Keterangan Agronomi |
| :--- | :--- | :--- | :--- |
| Nitrogen (N) | `N` | 0 - 200 mg/kg | Mendukung pertumbuhan vegetatif daun dan batang. |
| Fosfor (P) | `P` | 0 - 200 mg/kg | Berperan dalam perkembangan akar, pembungaan, dan pembentukan biji. |
| Kalium (K) | `K` | 0 - 250 mg/kg | Meningkatkan ketahanan tanaman terhadap cekaman kekeringan dan penyakit. |
| Suhu Udara | `temperature` | 5 - 50 °C | Menentukan laju metabolisme dan kesesuaian termal tanaman. |
| Kelembapan Relatif | `humidity` | 5 - 100 % | Memengaruhi laju transpirasi dan risiko kelembapan berlebih. |
| Tingkat Keasaman (pH) | `ph` | 3.0 - 10.0 | Mengatur ketersediaan unsur hara di dalam tanah. |
| Curah Hujan | `rainfall` | 0 - 500 mm | Menentukan kecukupan air, kebutuhan irigasi, atau manajemen drainase. |

---

## 3. Arsitektur Sistem & Struktur Folder

Aplikasi dibangun dengan arsitektur **MVT (Model-View-Template)** Django yang dipisahkan secara modular dari komponen *Machine Learning* (`ml_engine/`):

- **Alur Pelatihan (`ml_engine/train_evaluate.py`):** Membaca `dataset/Crop_recommendation.csv`, melakukan pembagian data *stratified* 70:30, melatih `RandomForestClassifier`, menghitung seluruh metrik evaluasi, dan menyimpan artefak `rf_crop_model.joblib` serta `evaluation_report.json` di `ml_engine/artifacts/`.
- **Alur Inferensi (`ml_engine/predictor.py`):** Memuat model `.joblib` dan laporan `.json` menggunakan `functools.lru_cache(maxsize=1)`, menerima input 7 fitur dari Django, menghitung probabilitas Top-3 komoditas via `predict_proba`, serta menghasilkan catatan curah hujan dan status pH.
- **Alur Web Django (`tanaman/`):**
  - `forms.py` (`AnalisisLahanForm`): Memvalidasi input pengguna (nama lahan, kategori kualitatif, dan 7 parameter numerik).
  - `views.py`: Menangani 2 rute utama, yaitu `rekomendasi_view` (`/`) dan `evaluasi_view` (`/evaluasi/`), serta menyuplai data JSON ke Chart.js.
  - `urls.py`: Mengarahkan `/` ke halaman Rekomendasi Tanaman dan `/evaluasi/` ke halaman Evaluasi Model (70:30).
  - `templates/tanaman/`: Berisi `base.html`, `rekomendasi.html`, dan `evaluasi.html`.

### Struktur Direktori Proyek Aktual

```text
P15_UAS/
├── manage.py
├── requirements.txt
├── db.sqlite3
├── README.md
├── PANDUAN_PRESENTASI.md
├── agro_rekomendasi/
│   ├── __init__.py
│   ├── asgi.py
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── dataset/
│   └── Crop_recommendation.csv
├── ml_engine/
│   ├── __init__.py
│   ├── train_evaluate.py
│   ├── predictor.py
│   └── artifacts/
│       ├── rf_crop_model.joblib
│       └── evaluation_report.json
└── tanaman/
    ├── __init__.py
    ├── admin.py
    ├── apps.py
    ├── forms.py
    ├── models.py
    ├── tests.py
    ├── urls.py
    ├── views.py
    ├── migrations/
    │   ├── __init__.py
    │   ├── 0001_initial.py
    │   ├── 0002_remove_analisislahan_wilayah.py
    │   └── 0003_delete_analisislahan.py
    └── templates/
        └── tanaman/
            ├── base.html
            ├── rekomendasi.html
            └── evaluasi.html
```

---

## 4. Metodologi & Ringkasan Evaluasi Model (70:30)

Pelatihan model menggunakan `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)` dengan skema pembagian data *stratified train-test split*:

- **Total Sampel:** 2.200 baris
- **Data Latih (70%):** 1.540 baris (70 sampel per kelas)
- **Data Uji (30%):** 660 baris (30 sampel per kelas)

### Ringkasan Metrik Evaluasi (`ml_engine/artifacts/evaluation_report.json`)

| Metrik Evaluasi | Nilai |
| :--- | :--- |
| **Accuracy** | **99.39%** |
| **Precision (Macro / Weighted)** | 99.42% / 99.42% |
| **Recall (Macro / Weighted)** | 99.39% / 99.39% |
| **F1-Score (Macro / Weighted)** | 99.39% / 99.39% |

### Urutan Feature Importance

1. `rainfall` (Curah Hujan): **21.95%**
2. `humidity` (Kelembapan): **20.90%**
3. `K` (Kalium): **17.54%**
4. `P` (Fosfor): **15.21%**
5. `N` (Nitrogen): **11.10%**
6. `temperature` (Suhu): **7.83%**
7. `ph` (pH Tanah): **5.47%**

### Analisis Singkat Confusion Matrix (22 x 22)

Dari **660** data uji, sebanyak **656** sampel terklasifikasi tepat pada diagonal utama (*True Positive*), dan hanya terdapat **4** kesalahan klasifikasi:
- **2** sampel aktual **Padi (`rice`)** diprediksi sebagai **Rami / Goni (`jute`)** (disebabkan kemiripan profil curah hujan tinggi dan kelembapan tinggi pada kedua komoditas).
- **1** sampel aktual **Kacang Urad (`blackgram`)** diprediksi sebagai **Jagung (`maize`)**.
- **1** sampel aktual **Kacang Lentil (`lentil`)** diprediksi sebagai **Kacang Ngengat (`mothbeans`)**.

---

## 5. Cara Instalasi & Menjalankan Aplikasi

Pastikan Python (disarankan Python 3.10+) sudah terpasang di sistem Anda.

1. **Buat dan aktifkan virtual environment:**
   - Windows (PowerShell):
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - Linux / macOS:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

2. **Pasang seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Latih ulang model dan hasilkan artefak evaluasi (opsional jika artefak sudah tersedia):**
   ```bash
   python ml_engine/train_evaluate.py
   ```

4. **Jalankan migrasi basis data Django dan pengujian otomatis:**
   ```bash
   python manage.py migrate
   python manage.py test
   ```

5. **Jalankan server pengembangan Django:**
   ```bash
   python manage.py runserver
   ```
   Buka browser dan akses `http://127.0.0.1:8000/` untuk halaman **Rekomendasi Tanaman** dan `http://127.0.0.1:8000/evaluasi/` untuk halaman **Evaluasi Model (70:30)**.
