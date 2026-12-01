# train_model.py
# Jalankan satu kali untuk membuat model dan hasil clustering.
# Contoh: python train_model.py "Tingkat Pengangguran Terbuka Menurut Provinsi, 2025.xlsx"

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

if len(sys.argv) < 2:
    raise SystemExit(
        'Gunakan: python train_model.py "nama_file_dataset.xlsx"'
    )

file_excel = Path(sys.argv[1])
if not file_excel.exists():
    raise FileNotFoundError(f"Dataset tidak ditemukan: {file_excel}")

raw = pd.read_excel(file_excel, header=None)

# Mengikuti struktur file Excel pada kode asli: data mulai baris ke-5,
# dengan kolom Provinsi, TPT Februari, dan TPT Agustus.
data = raw.iloc[4:, 0:3].copy()
data.columns = ["Provinsi", "TPT_Februari", "TPT_Agustus"]

data["Provinsi"] = data["Provinsi"].astype(str).str.strip()
data["TPT_Februari"] = pd.to_numeric(data["TPT_Februari"], errors="coerce")
data["TPT_Agustus"] = pd.to_numeric(data["TPT_Agustus"], errors="coerce")

data = data.dropna(subset=["Provinsi", "TPT_Februari", "TPT_Agustus"])
data = data[data["Provinsi"].str.upper() != "INDONESIA"].reset_index(drop=True)

if len(data) < 3:
    raise ValueError(
        "Data valid kurang dari 3 baris. Periksa kembali posisi header dan isi Excel."
    )

fitur = ["TPT_Februari", "TPT_Agustus"]
X = data[fitur]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Pemeriksaan jumlah cluster (opsional, untuk laporan/evaluasi).
hasil_uji = []
for k in range(2, min(7, len(data))):
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    label_uji = km.fit_predict(X_scaled)
    hasil_uji.append({
        "k": k,
        "inertia": km.inertia_,
        "silhouette": silhouette_score(X_scaled, label_uji)
    })

if hasil_uji:
    pd.DataFrame(hasil_uji).to_csv("evaluasi_jumlah_cluster.csv", index=False)

# Model akhir menggunakan 3 cluster seperti kode asli.
kmeans = KMeans(n_clusters=3, random_state=42, n_init=20)
data["Cluster"] = kmeans.fit_predict(X_scaled)

# Urutkan cluster berdasarkan rata-rata kedua nilai TPT.
urutan = (
    data.groupby("Cluster")[fitur]
    .mean()
    .mean(axis=1)
    .sort_values()
    .index.tolist()
)
nama_cluster = {
    cluster_asli: nama
    for cluster_asli, nama in zip(urutan, ["Rendah", "Sedang", "Tinggi"])
}
data["Kategori"] = data["Cluster"].map(nama_cluster)

joblib.dump(
    {
        "model": kmeans,
        "scaler": scaler,
        "features": fitur,
        "cluster_names": nama_cluster,
    },
    "model_tpt_kmeans.joblib",
)
data.to_csv("hasil_clustering_tpt_2025.csv", index=False)

silhouette_3 = silhouette_score(X_scaled, data["Cluster"])
print(f"Jumlah provinsi yang digunakan: {len(data)}")
print(f"Silhouette Score (k=3): {silhouette_3:.3f}")
print(data.groupby("Kategori")[fitur].mean().round(2))
print("\nFile model_tpt_kmeans.joblib dan hasil_clustering_tpt_2025.csv berhasil dibuat.")
