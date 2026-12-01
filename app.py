import io
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# =========================================================
# APLIKASI K-MEANS CLUSTERING TPT PROVINSI INDONESIA 2025
# Semua proses: upload Excel, preprocessing, modeling,
# evaluasi, visualisasi, prediksi, dan unduh hasil ada di sini.
# =========================================================

st.set_page_config(
    page_title="Clustering TPT Provinsi Indonesia 2025",
    page_icon="📊",
    layout="wide"
)

st.title("Pengelompokan TPT Provinsi Indonesia Tahun 2025")
st.write(
    "Aplikasi K-Means untuk mengelompokkan provinsi berdasarkan "
    "TPT Februari dan Agustus 2025."
)

st.info(
    "Unggah file Excel sumber data TPT 2025. Aplikasi akan melakukan "
    "preprocessing dan training K-Means secara langsung; tidak perlu "
    "menyediakan file model atau menjalankan train_model.py."
)

uploaded_file = st.file_uploader(
    "Pilih file Excel TPT 2025 (.xlsx)",
    type=["xlsx"]
)

@st.cache_data(show_spinner=False)
def read_and_prepare(file_bytes):
    # Format sumber data: data provinsi dimulai pada indeks baris 4,
    # tiga kolom pertama adalah Provinsi, TPT Februari, TPT Agustus.
    raw = pd.read_excel(io.BytesIO(file_bytes), header=None)

    if raw.shape[1] < 3 or len(raw) <= 4:
        raise ValueError(
            "Struktur Excel tidak sesuai. Diperlukan minimal 3 kolom "
            "dan data mulai dari baris Excel ke-5."
        )

    data = raw.iloc[4:, 0:3].copy()
    data.columns = ["Provinsi", "TPT_Februari", "TPT_Agustus"]

    data["Provinsi"] = data["Provinsi"].astype("string").str.strip()
    data["TPT_Februari"] = pd.to_numeric(
        data["TPT_Februari"], errors="coerce"
    )
    data["TPT_Agustus"] = pd.to_numeric(
        data["TPT_Agustus"], errors="coerce"
    )

    data = data.dropna(
        subset=["Provinsi", "TPT_Februari", "TPT_Agustus"]
    )
    data = data[
        data["Provinsi"].str.upper() != "INDONESIA"
    ].copy()

    data = data[
        (data["Provinsi"] != "") &
        (data["TPT_Februari"] >= 0) &
        (data["TPT_Agustus"] >= 0)
    ].reset_index(drop=True)

    if len(data) < 3:
        raise ValueError(
            f"Hanya ditemukan {len(data)} baris data valid. "
            "K-Means 3 cluster memerlukan minimal 3 data provinsi. "
            "Periksa kembali posisi baris dan kolom Excel."
        )

    return raw, data


def make_downloadable_model(model, scaler, features, cluster_names):
    buffer = io.BytesIO()
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": features,
            "cluster_names": cluster_names
        },
        buffer
    )
    buffer.seek(0)
    return buffer.getvalue()


if uploaded_file is not None:
    try:
        with st.spinner("Membaca dataset dan menjalankan K-Means..."):
            raw, data = read_and_prepare(uploaded_file.getvalue())

            features = ["TPT_Februari", "TPT_Agustus"]
            X = data[features]

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # Evaluasi beberapa nilai k. Batas k disesuaikan dengan
            # jumlah data agar tidak melebihi jumlah sampel.
            max_k = min(6, len(data) - 1)
            evaluation_rows = []

            for k in range(2, max_k + 1):
                km_test = KMeans(
                    n_clusters=k,
                    random_state=42,
                    n_init=20
                )
                labels_test = km_test.fit_predict(X_scaled)

                # Silhouette tidak terdefinisi jika hanya terbentuk
                # satu label atau setiap data menjadi cluster sendiri.
                if 1 < len(set(labels_test)) < len(data):
                    score = silhouette_score(X_scaled, labels_test)
                else:
                    score = np.nan

                evaluation_rows.append({
                    "Jumlah Cluster (k)": k,
                    "Inertia": km_test.inertia_,
                    "Silhouette Score": score
                })

            evaluation = pd.DataFrame(evaluation_rows)

            # Model akhir tetap menggunakan 3 cluster sesuai metode
            # pada notebook sumber.
            kmeans = KMeans(
                n_clusters=3,
                random_state=42,
                n_init=20
            )
            data["Cluster"] = kmeans.fit_predict(X_scaled)

            # Urutkan cluster dari rerata TPT terendah ke tertinggi.
            cluster_order = (
                data.groupby("Cluster")[features]
                .mean()
                .mean(axis=1)
                .sort_values()
                .index.tolist()
            )
            cluster_names = {
                old_cluster: category
                for old_cluster, category in zip(
                    cluster_order, ["Rendah", "Sedang", "Tinggi"]
                )
            }
            data["Kategori"] = data["Cluster"].map(cluster_names)

            final_silhouette = silhouette_score(
                X_scaled, data["Cluster"]
            )

        st.success("Dataset berhasil diproses dan model K-Means berhasil dibuat.")

        # -------------------- DATA UNDERSTANDING --------------------
        st.header("1. Data Understanding")
        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah provinsi valid", len(data))
        m2.metric("Jumlah variabel", "2")
        m3.metric("Jumlah cluster", "3")

        with st.expander("Lihat 10 baris pertama data Excel mentah"):
            st.dataframe(raw.head(10), use_container_width=True)

        st.subheader("Data yang digunakan")
        st.dataframe(data[["Provinsi"] + features], use_container_width=True)

        st.subheader("Statistik deskriptif")
        st.dataframe(
            data[features].describe().round(2),
            use_container_width=True
        )

        # -------------------- DATA PREPARATION --------------------
        st.header("2. Data Preparation")
        st.write(
            "Aplikasi mengambil tiga kolom pertama mulai indeks baris ke-4 "
            "(baris Excel ke-5), mengubah nilai TPT menjadi numerik, "
            "menghapus data kosong, dan mengecualikan baris agregat "
            "INDONESIA dari clustering."
        )
        st.caption(
            f"Jumlah data yang dipakai: {len(data)} provinsi. "
            "Kolom yang dipakai: Provinsi, TPT Februari, dan TPT Agustus."
        )

        # -------------------- MODELING & EVALUATION --------------------
        st.header("3. Modeling – K-Means Clustering")
        st.write(
            "StandardScaler digunakan untuk menyamakan skala kedua fitur. "
            "Model akhir menggunakan 3 cluster dengan random_state=42 "
            "dan n_init=20."
        )

        st.subheader("Pemeriksaan jumlah cluster")
        st.dataframe(
            evaluation.round(3),
            use_container_width=True,
            hide_index=True
        )

        if not evaluation.empty:
            left, right = st.columns(2)
            with left:
                fig, ax = plt.subplots()
                ax.plot(
                    evaluation["Jumlah Cluster (k)"],
                    evaluation["Inertia"],
                    marker="o"
                )
                ax.set_title("Elbow Method")
                ax.set_xlabel("Jumlah cluster (k)")
                ax.set_ylabel("Inertia")
                ax.grid(alpha=0.25)
                st.pyplot(fig)
                plt.close(fig)

            with right:
                fig, ax = plt.subplots()
                ax.plot(
                    evaluation["Jumlah Cluster (k)"],
                    evaluation["Silhouette Score"],
                    marker="o"
                )
                ax.set_title("Silhouette Score")
                ax.set_xlabel("Jumlah cluster (k)")
                ax.set_ylabel("Silhouette")
                ax.grid(alpha=0.25)
                st.pyplot(fig)
                plt.close(fig)

        st.header("4. Evaluation")
        st.metric("Silhouette Score (k=3)", f"{final_silhouette:.3f}")

        profile = (
            data.groupby(["Cluster", "Kategori"])[features]
            .mean()
            .round(2)
        )
        counts = (
            data.groupby(["Cluster", "Kategori"])
            .size()
            .rename("Jumlah Provinsi")
        )
        st.subheader("Karakteristik setiap cluster")
        st.dataframe(
            profile.join(counts),
            use_container_width=True
        )

        st.subheader("Hasil clustering setiap provinsi")
        categories = ["Rendah", "Sedang", "Tinggi"]
        selected_categories = st.multiselect(
            "Filter kategori",
            options=categories,
            default=categories
        )
        filtered = data[data["Kategori"].isin(selected_categories)]
        st.dataframe(
            filtered.sort_values(["Cluster", "Provinsi"]),
            use_container_width=True,
            hide_index=True
        )

        # -------------------- VISUALIZATION --------------------
        st.subheader("Visualisasi hasil clustering")
        fig, ax = plt.subplots(figsize=(9, 6))
        for category, part in data.groupby("Kategori"):
            ax.scatter(
                part["TPT_Februari"],
                part["TPT_Agustus"],
                label=category,
                s=70
            )
            for _, row in part.iterrows():
                ax.annotate(
                    str(row["Provinsi"]).title(),
                    (row["TPT_Februari"], row["TPT_Agustus"]),
                    fontsize=7,
                    alpha=0.8
                )

        ax.set_xlabel("TPT Februari 2025 (%)")
        ax.set_ylabel("TPT Agustus 2025 (%)")
        ax.set_title("Hasil K-Means Clustering TPT Provinsi 2025")
        ax.legend(title="Kategori")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Jumlah provinsi pada setiap kategori")
        category_counts = (
            data["Kategori"]
            .value_counts()
            .reindex(categories, fill_value=0)
        )
        st.bar_chart(category_counts)

        # -------------------- PREDICTION --------------------
        st.header("5. Prediksi kategori TPT baru")
        st.write(
            "Masukkan dua nilai TPT untuk mengetahui cluster terdekat "
            "berdasarkan model yang dilatih dari data yang diunggah."
        )
        c1, c2 = st.columns(2)
        with c1:
            feb_value = st.number_input(
                "TPT Februari (%)",
                min_value=0.0,
                max_value=100.0,
                value=4.0,
                step=0.1
            )
        with c2:
            aug_value = st.number_input(
                "TPT Agustus (%)",
                min_value=0.0,
                max_value=100.0,
                value=4.0,
                step=0.1
            )

        if st.button("Prediksi kategori", type="primary"):
            new_data = pd.DataFrame(
                [[feb_value, aug_value]],
                columns=features
            )
            new_scaled = scaler.transform(new_data)
            predicted_cluster = int(kmeans.predict(new_scaled)[0])
            predicted_category = cluster_names[predicted_cluster]
            st.success(
                f"Kategori TPT yang diprediksi: {predicted_category}"
            )

        # -------------------- DOWNLOAD --------------------
        st.header("6. Unduh hasil")
        csv_bytes = data.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Unduh hasil clustering (CSV)",
            data=csv_bytes,
            file_name="hasil_clustering_tpt_2025.csv",
            mime="text/csv"
        )

        model_bytes = make_downloadable_model(
            kmeans, scaler, features, cluster_names
        )
        st.download_button(
            "Unduh model K-Means",
            data=model_bytes,
            file_name="model_tpt_kmeans.joblib",
            mime="application/octet-stream"
        )

        st.caption(
            "Catatan: kategori Rendah, Sedang, dan Tinggi ditentukan "
            "berdasarkan urutan rata-rata TPT kedua fitur. Prediksi "
            "mengelompokkan nilai baru ke cluster hasil data pelatihan; "
            "bukan ramalan TPT masa depan."
        )

    except Exception as error:
        st.error(f"Terjadi kesalahan saat memproses file: {error}")
        st.warning(
            "Pastikan file Excel memiliki data mulai baris ke-5, "
            "dengan kolom A = Provinsi, kolom B = TPT Februari, "
            "dan kolom C = TPT Agustus."
        )
else:
    st.subheader("Cara menggunakan aplikasi")
    st.markdown(
        """
        1. Siapkan file Excel **Tingkat Pengangguran Terbuka Menurut Provinsi, 2025**.
        2. Unggah file melalui kotak upload di atas.
        3. Tunggu sampai proses preprocessing dan K-Means selesai.
        4. Lihat hasil clustering, evaluasi, grafik, dan gunakan fitur prediksi.
        5. Unduh hasil clustering dalam format CSV atau model K-Means.
        """
    )
