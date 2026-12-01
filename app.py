# app.py
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_tpt_kmeans.joblib"
DATA_PATH = BASE_DIR / "hasil_clustering_tpt_2025.csv"

st.set_page_config(
    page_title="Clustering TPT 2025",
    page_icon="📊",
    layout="wide",
)

st.title("Pengelompokan TPT Provinsi Indonesia Tahun 2025")
st.write(
    "Aplikasi pengelompokan provinsi menggunakan algoritma K-Means "
    "berdasarkan TPT Februari dan Agustus 2025."
)

# Pastikan file hasil training sudah tersedia.
if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error(
        "File model atau hasil clustering belum tersedia. "
        "Jalankan train_model.py terlebih dahulu untuk membuat "
        "model_tpt_kmeans.joblib dan hasil_clustering_tpt_2025.csv, "
        "kemudian unggah kedua file tersebut ke repository GitHub."
    )
    st.stop()

@st.cache_resource
def load_model(path):
    return joblib.load(path)

@st.cache_data
def load_results(path):
    return pd.read_csv(path)

paket = load_model(str(MODEL_PATH))
hasil = load_results(str(DATA_PATH))

required_columns = {
    "Provinsi", "TPT_Februari", "TPT_Agustus", "Cluster", "Kategori"
}
if not required_columns.issubset(hasil.columns):
    st.error("Kolom pada hasil_clustering_tpt_2025.csv tidak sesuai.")
    st.stop()

# Ringkasan
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah provinsi", len(hasil))
c2.metric("Jumlah kategori", hasil["Kategori"].nunique())
c3.metric("Variabel TPT", "Februari & Agustus")

st.divider()
st.subheader("Hasil pengelompokan provinsi")

kategori_tersedia = ["Rendah", "Sedang", "Tinggi"]
pilihan = st.multiselect(
    "Filter kategori",
    options=kategori_tersedia,
    default=kategori_tersedia,
)
tampil = hasil[hasil["Kategori"].isin(pilihan)].copy()
st.dataframe(tampil, use_container_width=True, hide_index=True)

st.subheader("Jumlah provinsi pada setiap kategori")
urutan_kategori = ["Rendah", "Sedang", "Tinggi"]
jumlah = (
    hasil["Kategori"]
    .value_counts()
    .reindex(urutan_kategori, fill_value=0)
)
st.bar_chart(jumlah)

st.subheader("Visualisasi hasil clustering")
st.scatter_chart(
    hasil,
    x="TPT_Februari",
    y="TPT_Agustus",
    color="Kategori",
    size=80,
)

st.subheader("Rata-rata TPT setiap kategori")
profil = (
    hasil.groupby("Kategori")[["TPT_Februari", "TPT_Agustus"]]
    .mean()
    .reindex(urutan_kategori)
    .dropna(how="all")
)
st.dataframe(profil.round(2), use_container_width=True)

st.divider()
st.subheader("Prediksi kategori data TPT baru")
col1, col2 = st.columns(2)
with col1:
    feb = st.number_input(
        "TPT Februari (%)",
        min_value=0.0,
        max_value=100.0,
        value=4.0,
        step=0.1,
    )
with col2:
    ags = st.number_input(
        "TPT Agustus (%)",
        min_value=0.0,
        max_value=100.0,
        value=4.0,
        step=0.1,
    )

if st.button("Prediksi kategori", type="primary"):
    X_baru = pd.DataFrame(
        [[feb, ags]],
        columns=paket["features"],
    )
    X_baru_scaled = paket["scaler"].transform(X_baru)
    cluster = int(paket["model"].predict(X_baru_scaled)[0])
    kategori = paket["cluster_names"][cluster]
    st.success(f"Kategori TPT yang diprediksi: **{kategori}**")
    st.caption(
        "Hasil prediksi berdasarkan model K-Means yang telah dilatih "
        "menggunakan data TPT provinsi tahun 2025."
    )
