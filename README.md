# Jahis Coffee — Demand Forecasting & Menu Performance API

## Deploy ke Vercel

Proyek ini sudah dilengkapi dengan `api/index.py` dan `vercel.json` untuk deploy FastAPI sebagai serverless function.

1. Push repository ke GitHub/GitLab/Bitbucket.
2. Import repository tersebut ke Vercel.
3. Biarkan framework/preset sebagai konfigurasi Python; tidak perlu perintah build khusus.
4. Deploy, lalu akses `/health` untuk memastikan model berhasil dimuat.

Endpoint utama:
- `/health`
- `/forecast?days=7`
- `/docs`

Repositori ini berisi komponen **Machine Learning (Traditional AI)** dan **REST API Serving** untuk proyek Capstone **Asah 2026 (Tim A26-CS269)** dengan studi kasus UMKM **Jahis Coffee**.

---

## 1. Permasalahan yang Diselesaikan (Problem Statement)

**Jahis Coffee** merupakan UMKM kuliner berbasis kopi yang berlokasi di area kampus. Selama ini, pencatatan transaksi masih dilakukan secara manual menggunakan nota kertas tanpa rekapitulasi tren permintaan produk. Kondisi tersebut menyulitkan pengelola kafe dalam memperkirakan kebutuhan stok harian serta mengantisipasi lonjakan pesanan pada jam-jam padat perkuliahan.

Model Machine Learning pada repositori ini dikembangkan untuk menyelesaikan dua kebutuhan utama operasional kafe:
1. **Demand Forecasting Harian:** Memprediksi jumlah penjualan (*cup* terjual) untuk setiap menu selama 1 hingga 30 hari ke depan guna membantu perencanaan stok bahan baku dan kesiapan antrean.
2. **Menu Performance Ranking:** Mengurutkan performa menu secara otomatis dari produk dengan estimasi penjualan tertinggi (*best seller*) hingga terendah berdasarkan hasil prediksi periode berjalan.

---

## 2. Sumber Data & Teknologi (Data Sources & Tech Stack)

### Sumber Data
* **Data Transaksi & Katalog Menu Jahis Coffee:** Diperoleh melalui wawancara langsung dan observasi operasional dengan pemilik UMKM Jahis Coffee, mencakup daftar menu utama dan pola penjualan harian di lingkungan kampus (hari perkuliahan vs akhir pekan).
* **Dataset Historis Terstruktur (`data/jahis_history.csv`):** Rekap penjualan harian berformat *time-series* tabular untuk 6 menu *best seller* utama (*Supresso*, *Creamy Aren Latte*, *Americano*, *Sea Salt*, *Coklat*, dan *Matcha Latte*).

### Library & Framework
* **Data Processing & Feature Engineering:** `pandas`, `numpy`
* **Machine Learning & Model Persistence:** `scikit-learn`, `xgboost`, `joblib`
* **REST API & Web Server:** `fastapi`, `uvicorn`, `pydantic`

---

## 3. Tahapan Preprocessing & Feature Engineering

Sebelum dilatih ke dalam model regresi *time-series*, data historis melalui tahapan *preprocessing* berikut:
1. **Pengurutan Kronologis:** Mengurutkan data berdasarkan nama menu (`menu_name`) dan tanggal transaksi (`date`) secara menaik.
2. **Ekstraksi Fitur Kalender:** Membentuk fitur `day_of_week`, `is_weekend`, `day_of_month`, dan `month` untuk menangkap perbedaan pola keramaian antara hari kuliah (*weekday*) dan akhir pekan (*weekend*).
3. **Lag & Rolling Window Features:**
   * `lag_1`: Jumlah penjualan menu pada 1 hari sebelumnya ($t-1$).
   * `lag_7`: Jumlah penjualan menu pada hari yang sama di minggu sebelumnya ($t-7$).
   * `rolling_mean_7`: Rata-rata bergerak penjualan selama 7 hari terakhir per menu.
4. **Pembersihan & Encoding:** Menghapus baris awal yang memiliki nilai `NaN` akibat pergeseran *lag* (`dropna`) dan menerapkan **One-Hot Encoding** pada kolom kategorikal (`menu_name` dan `category`).
5. **Time-Based Data Splitting:** Membagi data secara kronologis (**80% Data Latih** dan **20% Data Uji**) tanpa pengacakan (*no shuffling*) untuk mencegah *data leakage*.

---

## 4. Perbandingan Model & Pemilihan Model Terbaik

Eksperimen dilakukan dengan membandingkan dua algoritma *ensemble tree-based*, yaitu **Random Forest Regressor** dan **XGBoost Regressor**, menggunakan metrik evaluasi **MAE** (*Mean Absolute Error*) dan **RMSE** (*Root Mean Squared Error*) dalam satuan *cup*:

| Model | Konfigurasi Utama | MAE (Cup) | RMSE (Cup) | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Random Forest Regressor** | `n_estimators=200`, `max_depth=10`, `random_state=42` | **3.19** | **3.94** | **Model Terpilih** |
| **XGBoost Regressor** | `n_estimators=200`, `learning_rate=0.05`, `max_depth=5` | 3.25 | 4.06 | Pembanding |

### Alasan Pemilihan Model Terbaik
**Random Forest Regressor** dipilih sebagai model produksi (`models/jahis_forecast_model.joblib`) karena menghasilkan nilai **MAE (3.19 cup)** dan **RMSE (3.94 cup)** yang lebih rendah dibandingkan XGBoost pada data uji. Selain memiliki galat prediksi rata-rata yang lebih kecil, pendekatan *bagging* pada Random Forest terbukti lebih stabil terhadap fluktuasi harian pada dataset skala UMKM tanpa mengalami *overfitting*.

---

## 5. Struktur Direktori Proyek

```text
jahis-coffee-forecasting/
├── app/
│   └── main.py                       # REST API FastAPI (/health & /forecast)
├── data/
│   └── jahis_history.csv             # Dataset riwayat penjualan harian per menu
├── models/
│   └── jahis_forecast_model.joblib   # Artefak model Random Forest terlatih
├── notebook/
│   └── forecasting-experiment.ipynb  # Eksperimen EDA & perbandingan model
├── train.py                          # Skrip training & pembaruan model lokal
├── requirements.txt                  # Daftar dependensi library Python
├── .gitignore                        # Pengecualian file cache & virtual environment
└── README.md                         # Dokumentasi proyek# jahis-coffee-forecasting
# jahis-coffee-forecasting
