# Deployment Streamlit - Clustering TPT 2025

## File
- `train_model.py`: training model dari file Excel.
- `app.py`: aplikasi Streamlit.
- `requirements.txt`: dependensi untuk Streamlit Cloud.

## Persiapan model (jalankan di komputer lokal)
1. Letakkan file Excel dataset TPT di folder proyek.
2. Install dependensi: `pip install -r requirements.txt`
3. Jalankan:
   `python train_model.py "nama_file_dataset.xlsx"`
4. Pastikan dua file berikut berhasil dibuat:
   - `model_tpt_kmeans.joblib`
   - `hasil_clustering_tpt_2025.csv`

## Deploy ke Streamlit Community Cloud
Upload ke satu repository GitHub:
- `app.py`
- `requirements.txt`
- `model_tpt_kmeans.joblib`
- `hasil_clustering_tpt_2025.csv`

Lalu di Streamlit Community Cloud pilih repository, branch, dan main file `app.py`.

Catatan: file Excel tidak harus ikut di-deploy jika model dan CSV hasil training sudah dibuat.
