# Dashboard: Seleksi Fitur dengan GA dan SA pada SVM-RBF

Dashboard Streamlit untuk hasil eksperimen seleksi fitur wrapper (GA-SVM dan SA-SVM) dibandingkan dengan
SVM random search pada data UCI Sonar dan HCC Survival.

## Isi folder

```
app.py               # aplikasi Streamlit
ga_sa_svm.py         # algoritma (sama dengan notebook): data, fitness, RS, GA, SA, evaluasi uji
requirements.txt     # paket yang dibutuhkan
.streamlit/config.toml
data/                # sonar.all-data, hcc-data.txt (UCI, CC BY 4.0)
hasil/               # hasil eksperimen dari notebook (CSV)
```

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru, lalu unggah **seluruh isi folder ini** (termasuk folder `data/`, `hasil/`
   dan `.streamlit/`).
2. Buka https://share.streamlit.io, masuk dengan akun GitHub, pilih **Create app**.
3. Pilih repository dan branch, isi **Main file path** dengan `app.py`, lalu **Deploy**.
4. Tunggu beberapa menit sampai paket dari `requirements.txt` selesai dipasang.

## Halaman dashboard

- **Ringkasan**: kartu hasil tiap metode, akurasi CV vs uji, jumlah fitur terpilih.
- **Konvergensi**: rata-rata 5 seed dengan pita min–maks, titik 95% peningkatan, dan tabel kecepatan konvergensi.
- **Hyperparameter**: hyperparameter terbaik, semua kandidat yang diuji, grafik hasil tuning, serta C dan γ tiap run.
- **Detail per run**: confusion matrix (heatmap) model akhir dan run pilihan, beserta fitur terpilih.
- **Coba sendiri**: menjalankan satu run GA/SA/random search dengan parameter pilihan.
- **Tentang metode**: alur penelitian dan ilustrasi perhitungan langkah demi langkah untuk random search, GA
  (dekode kromosom, fitness, roulette, crossover, mutasi, elitism) dan SA (multi-start, Metropolis, pendinginan,
  restart) dengan angka sungguhan dari dataset terpilih.

Hasil di semua halaman kecuali "Coba sendiri" dan ilustrasi dibaca dari folder `hasil/` dan tidak dihitung ulang.
