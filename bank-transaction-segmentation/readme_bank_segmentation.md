# Bank Transaction Segmentation & Classification

**Author:** Muhammad Ajar Danu Wiratama ([GitHub: @ajardanu](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fajardanu))  
**Domain:** Retail Banking / Customer & Transaction Analytics  
**Pipeline:** Unsupervised Learning (K-Means + PCA) -> Supervised Learning (Decision Tree & Random Forest)

---

## Ringkasan Proyek

Proyek ini membangun alur *end-to-end machine learning* pada dataset transaksi perbankan (`2.537` baris mentah, `16` kolom) yang terdiri dari dua tahap utama:

1. **Clustering (`01_bank_transaction_clustering.ipynb`)**: Pembersihan data (duplikasi, *missing values*, dan *outlier* IQR), standardisasi fitur numerik, *encoding* fitur kategorikal, reduksi dimensi menggunakan PCA 2D, dan segmentasi menggunakan **K-Means (`k = 3`)**.
2. **Classification (`02_bank_transaction_classification.ipynb`)**: Pelatihan model klasifikasi (**Decision Tree** dan **Random Forest**) untuk memprediksi label segmen hasil clustering pada `2.267` baris data bersih dengan rasio *train-test split* `80:20`.

## Struktur Repositori yang Direkomendasikan

```text
bank-transaction-segmentation/
├── notebooks/
│   ├── 01_bank_transaction_clustering.ipynb
│   └── 02_bank_transaction_classification.ipynb
├── data/
│   └── data_clustering.csv
├── models/
│   ├── kmeans_clustering.joblib
│   ├── pca_clustering.joblib
│   ├── decision_tree_classifier.joblib
│   └── random_forest_classifier.joblib
├── requirements.txt
└── README.md
```

## Ringkasan Hasil Eksperimen

| Tahap | Model / Metode | Metrik Utama | Hasil |
| :--- | :--- | :--- | :--- |
| Preprocessing | Deduplikasi + Imputasi + 1,5x IQR | Baris Akhir | `2.267` baris (dari `2.537` mentah) |
| Clustering | K-Means (`k = 3`, Pre-PCA) | Silhouette Score | `0,5409` |
| Clustering | K-Means (`k = 3`, PCA 2D) | Silhouette Score | `0,5418` |
| Classification | Decision Tree Classifier | Accuracy / F1-Score | `1,00` / `1,00` |
| Classification | Random Forest Classifier | Accuracy / F1-Score | `1,00` / `1,00` |

## Limitations & Future Work (Audit Metodologi)

Sebagai bagian dari praktik *data science* yang transparan, evaluasi pasca-eksperimen menemukan empat keterbatasan teknis yang menjadi prioritas perbaikan pada iterasi berikutnya (*v2*):

1. **Dominasi Fitur Tanggal Tanpa Scaling**: `StandardScaler` hanya diterapkan pada 5 fitur numerik utama (`TransactionAmount`, `CustomerAge`, `TransactionDuration`, `LoginAttempts`, `AccountBalance`, SD ~`1,0`), sedangkan `TransactionDate` (`LabelEncoder` `0`–`2.485`, SD `723,10`) dan `PreviousTransactionDate` (`0`–`360`, SD `103,71`) tidak di-scaling. Akibatnya, K-Means mempartisi data berdasarkan urutan tanggal transaksi, bukan perbedaan perilaku finansial.
   - *Rencana Perbaikan:* Ekstrak fitur perilaku waktu yang bermakna (*recency* / selisih hari antar transaksi, jam transaksi) dan terapkan scaling seragam pada seluruh fitur numerik sebelum PCA dan K-Means.
2. **Skor Klasifikasi `1,00` (Trivial Boundary)**: Akurasi sempurna `1,00` pada Decision Tree dan Random Forest muncul karena kedua model hanya mempelajari batas pemotongan `TransactionDate` dari hasil K-Means.
   - *Rencana Perbaikan:* Evaluasi ulang klasifikasi setelah fitur tanggal mentah diganti dan tambahkan *cross-validation* serta *hyperparameter tuning* (`GridSearchCV` / `RandomizedSearchCV`).
3. **Hilangnya Variasi `LoginAttempts` Akibat Filter IQR**: Pemangkasan outlier `1,5 x IQR` membuat `LoginAttempts` menjadi 100% konstan (`1,0` pada skala asli, SD `0,0`), sehingga sinyal anomali percobaan login (`> 1`) ikut terhapus.
   - *Rencana Perbaikan:* Gunakan *winsorizing* atau transformasi log pada fitur nominal transaksi tanpa memangkas sinyal anomali `LoginAttempts`.
4. **Standardisasi Artefak & Kebersihan Notebook**: Model scikit-learn sebelumnya disimpan dengan ekstensi `.h5` menggunakan `joblib.dump`.
   - *Rencana Perbaikan:* Standarkan penyimpanan model scikit-learn ke ekstensi `.joblib` dan bersihkan sel kosong/instruksi rubrik sebelum *deployment*.

## Cara Menjalankan

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

1. Jalankan `notebooks/01_bank_transaction_clustering.ipynb` di Google Colab atau Jupyter Notebook untuk menghasilkan `data/data_clustering.csv` dan artefak clustering.
2. Jalankan `notebooks/02_bank_transaction_classification.ipynb` untuk melatih dan mengevaluasi model klasifikasi.
