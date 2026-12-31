
# =====================================================
# APLIKASI CLUSTERING KUALITAS AIR SUNGAI
# MENGGUNAKAN ALGORITMA K-MEANS
# =====================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Clustering Kualitas Air Sungai",
    page_icon="💧",
    layout="wide"
)

st.title("💧 Pengelompokan Kualitas Air Sungai")
st.subheader("Menggunakan Algoritma K-Means")

st.write(
    """
    Aplikasi ini digunakan untuk mengelompokkan lokasi
    pengambilan sampel air sungai berdasarkan enam
    parameter kualitas air menggunakan algoritma K-Means.
    """
)

st.divider()


# =====================================================
# 2. MENENTUKAN PARAMETER PENELITIAN
# =====================================================

fitur = [
    "Temp",
    "D.O. (mg/l)",
    "PH",
    "CONDUCTIVITY (µmhos/cm)",
    "B.O.D. (mg/l)",
    "NITRATENAN N+ NITRITENANN (mg/l)"
]

kolom_identitas = [
    "STATION CODE",
    "LOCATIONS",
    "STATE",
    "year"
]


# =====================================================
# 3. UPLOAD DATASET
# =====================================================

st.header("1. Upload Dataset")

file = st.file_uploader(
    "Unggah dataset kualitas air sungai (CSV)",
    type=["csv"]
)

if file is not None:

    # Membaca dataset
    try:
        df = pd.read_csv(file, encoding="latin1")
    except Exception as e:
        st.error(f"Dataset gagal dibaca: {e}")
        st.stop()

    st.success("Dataset berhasil diunggah!")

    st.write("### Data Awal")
    st.dataframe(df.head(10), use_container_width=True)

    st.write("### Informasi Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Baris", df.shape[0])
    col2.metric("Jumlah Kolom", df.shape[1])
    col3.metric("Jumlah Duplikat", int(df.duplicated().sum()))


    # =================================================
    # 4. VALIDASI KOLOM
    # =================================================

    st.header("2. Pemeriksaan Kolom")

    kolom_wajib = fitur + kolom_identitas

    kolom_tidak_ada = [
        kolom for kolom in kolom_wajib
        if kolom not in df.columns
    ]

    if kolom_tidak_ada:
        st.error(
            f"Kolom berikut tidak ditemukan: {kolom_tidak_ada}"
        )
        st.stop()

    st.success("Seluruh kolom penelitian tersedia.")


    # =================================================
    # 5. PEMBERSIHAN DATA
    # =================================================

    st.header("3. Pembersihan Data")

    data = df[kolom_identitas + fitur].copy()

    # Mengubah parameter menjadi numerik
    for kolom in fitur:
        data[kolom] = pd.to_numeric(
            data[kolom],
            errors="coerce"
        )

    # Mengubah nilai tak hingga menjadi NaN
    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Membersihkan nama lokasi
    data["LOCATIONS"] = (
        data["LOCATIONS"]
        .astype("string")
        .str.upper()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.rstrip("., ")
    )

    # Menghapus lokasi kosong
    data = data[
        data["LOCATIONS"].notna()
        & (data["LOCATIONS"] != "")
        & (~data["LOCATIONS"].str.lower().isin(
            ["nan", "none", "<na>"]
        ))
    ].copy()

    jumlah_awal = len(data)

    # Menampilkan missing value
    st.write("### Jumlah Missing Value Sebelum Penghapusan")

    missing = data[fitur].isna().sum()

    st.dataframe(
        missing.rename("Jumlah NaN").to_frame()
    )

    # Menghapus baris yang memiliki NaN pada salah satu fitur
    data_bersih = data.dropna(
        subset=fitur,
        how="any"
    ).copy()

    jumlah_akhir = len(data_bersih)
    jumlah_dihapus = jumlah_awal - jumlah_akhir

    col1, col2, col3 = st.columns(3)

    col1.metric("Data Sebelum", jumlah_awal)
    col2.metric("Data Dihapus", jumlah_dihapus)
    col3.metric("Data Bersih", jumlah_akhir)

    st.write("### Data Setelah Pembersihan")
    st.dataframe(
        data_bersih.head(10),
        use_container_width=True
    )

    if data_bersih.empty:
        st.error("Tidak ada data lengkap untuk dianalisis.")
        st.stop()


    # =================================================
    # 6. AGREGASI BERDASARKAN LOKASI
    # =================================================

    st.header("4. Pengelompokan Data Berdasarkan Lokasi")

    st.info(
        """
        Setiap lokasi menjadi satu objek clustering.
        Data dari beberapa tahun pada nama lokasi yang
        sama dirata-ratakan terlebih dahulu.
        """
    )

    data_per_lokasi = (
        data_bersih
        .groupby("LOCATIONS", as_index=False)
        .agg({
            "Temp": "mean",
            "D.O. (mg/l)": "mean",
            "PH": "mean",
            "CONDUCTIVITY (µmhos/cm)": "mean",
            "B.O.D. (mg/l)": "mean",
            "NITRATENAN N+ NITRITENANN (mg/l)": "mean"
        })
    )

    st.metric(
        "Jumlah Lokasi Pengambilan Sampel",
        len(data_per_lokasi)
    )

    st.dataframe(
        data_per_lokasi,
        use_container_width=True
    )

    if len(data_per_lokasi) < 3:
        st.error(
            "Jumlah lokasi terlalu sedikit untuk evaluasi clustering."
        )
        st.stop()


    # =================================================
    # 7. STATISTIK DESKRIPTIF
    # =================================================

    st.header("5. Statistik Deskriptif")

    statistik = data_per_lokasi[fitur].describe().T

    st.dataframe(
        statistik,
        use_container_width=True
    )


    # =================================================
    # 8. STANDARDISASI DATA
    # =================================================

    st.header("6. Standardisasi Data")

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        data_per_lokasi[fitur]
    )

    st.success("Standardisasi data berhasil dilakukan.")

    st.dataframe(
        pd.DataFrame(
            X_scaled,
            columns=fitur
        ).head(10),
        use_container_width=True
    )


    # =================================================
    # 9. ELBOW METHOD
    # =================================================

    st.header("7. Penentuan Jumlah Cluster - Elbow Method")

    batas_k = min(10, len(data_per_lokasi) - 1)

    inertia = []

    for k in range(1, batas_k + 1):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(X_scaled)

        inertia.append(model.inertia_)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        range(1, batas_k + 1),
        inertia,
        marker="o"
    )

    ax.set_title("Elbow Method")
    ax.set_xlabel("Jumlah Cluster (K)")
    ax.set_ylabel("SSE / Inertia")
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)


    # =================================================
    # 10. SILHOUETTE SCORE
    # =================================================

    st.header("8. Evaluasi Silhouette Score")

    skor_silhouette = []

    for k in range(2, batas_k + 1):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        label = model.fit_predict(X_scaled)

        skor = silhouette_score(
            X_scaled,
            label
        )

        skor_silhouette.append({
            "Jumlah Cluster": k,
            "Silhouette Score": skor
        })

    evaluasi = pd.DataFrame(skor_silhouette)

    st.dataframe(
        evaluasi,
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        evaluasi["Jumlah Cluster"],
        evaluasi["Silhouette Score"],
        marker="o"
    )

    ax.set_title("Evaluasi Silhouette Score")
    ax.set_xlabel("Jumlah Cluster")
    ax.set_ylabel("Silhouette Score")
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)


    # =================================================
    # 11. PROSES K-MEANS
    # =================================================

    st.header("9. Proses Clustering K-Means")

    jumlah_cluster = st.selectbox(
        "Pilih Jumlah Cluster",
        options=list(range(2, batas_k + 1)),
        index=0
    )

    if st.button("Jalankan K-Means", type="primary"):

        kmeans = KMeans(
            n_clusters=jumlah_cluster,
            random_state=42,
            n_init=10
        )

        label_cluster = kmeans.fit_predict(X_scaled)

        data_per_lokasi["Cluster"] = label_cluster

        sse = kmeans.inertia_

        silhouette = silhouette_score(
            X_scaled,
            label_cluster
        )

        st.success("Clustering berhasil dilakukan!")

        # ---------------------------------------------
        # 12. HASIL EVALUASI
        # ---------------------------------------------

        st.header("10. Hasil Evaluasi K-Means")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Jumlah Cluster",
            jumlah_cluster
        )

        col2.metric(
            "SSE",
            f"{sse:.4f}"
        )

        col3.metric(
            "Silhouette Score",
            f"{silhouette:.4f}"
        )


        # ---------------------------------------------
        # 13. DISTRIBUSI CLUSTER
        # ---------------------------------------------

        st.header("11. Distribusi Data Hasil Clustering")

        jumlah_lokasi = (
            data_per_lokasi["Cluster"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.barplot(
            x=jumlah_lokasi.index.astype(str),
            y=jumlah_lokasi.values,
            hue=jumlah_lokasi.index.astype(str),
            palette="Set2",
            legend=False,
            ax=ax
        )

        for i, nilai in enumerate(jumlah_lokasi.values):
            ax.text(
                i,
                nilai,
                str(nilai),
                ha="center",
                va="bottom"
            )

        ax.set_title("Jumlah Lokasi Setiap Cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Jumlah Lokasi")

        st.pyplot(fig)
        plt.close(fig)


        # ---------------------------------------------
        # 14. PROFIL CLUSTER
        # ---------------------------------------------

        st.header("12. Profil Karakteristik Cluster")

        profil_cluster = (
            data_per_lokasi
            .groupby("Cluster")[fitur]
            .mean()
            .round(3)
        )

        st.dataframe(
            profil_cluster,
            use_container_width=True
        )

        st.write("### Perbandingan Parameter Setiap Cluster")

        fig, ax = plt.subplots(figsize=(13, 6))

        profil_cluster.T.plot(
            kind="bar",
            colormap="Set2",
            ax=ax
        )

        ax.set_title("Rata-Rata Parameter Kualitas Air Setiap Cluster")
        ax.set_xlabel("Parameter")
        ax.set_ylabel("Nilai Rata-Rata")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(title="Cluster")

        st.pyplot(fig)
        plt.close(fig)


        # ---------------------------------------------
        # 15. VISUALISASI PCA
        # ---------------------------------------------

        st.header("13. Visualisasi Hasil Clustering")

        pca = PCA(n_components=2)

        hasil_pca = pca.fit_transform(X_scaled)

        data_per_lokasi["PCA1"] = hasil_pca[:, 0]
        data_per_lokasi["PCA2"] = hasil_pca[:, 1]

        fig, ax = plt.subplots(figsize=(10, 7))

        sns.scatterplot(
            data=data_per_lokasi,
            x="PCA1",
            y="PCA2",
            hue="Cluster",
            palette="Set2",
            s=100,
            ax=ax
        )

        ax.set_title(
            "Visualisasi Pengelompokan Kualitas Air Sungai"
        )

        ax.set_xlabel("Komponen Utama 1 (PCA1)")
        ax.set_ylabel("Komponen Utama 2 (PCA2)")
        ax.legend(title="Cluster")
        ax.grid(True)

        st.pyplot(fig)
        plt.close(fig)


        # ---------------------------------------------
        # 16. DAFTAR LOKASI SETIAP CLUSTER
        # ---------------------------------------------

        st.header("14. Daftar Lokasi Berdasarkan Cluster")

        for cluster in sorted(
            data_per_lokasi["Cluster"].unique()
        ):

            st.subheader(f"Cluster {cluster}")

            daftar = data_per_lokasi[
                data_per_lokasi["Cluster"] == cluster
            ][["LOCATIONS"] + fitur]

            st.write(
                f"Jumlah lokasi: {len(daftar)}"
            )

            st.dataframe(
                daftar.reset_index(drop=True),
                use_container_width=True
            )


        # ---------------------------------------------
        # 17. HASIL AKHIR
        # ---------------------------------------------

        st.header("15. Hasil Akhir Clustering")

        st.dataframe(
            data_per_lokasi,
            use_container_width=True
        )

        # ---------------------------------------------
        # 18. DOWNLOAD HASIL
        # ---------------------------------------------

        st.header("16. Unduh Hasil Penelitian")

        csv_hasil = data_per_lokasi.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="📥 Download Hasil Clustering CSV",
            data=csv_hasil,
            file_name="Hasil_Clustering_Kualitas_Air.csv",
            mime="text/csv"
        )

        csv_evaluasi = evaluasi.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="📥 Download Evaluasi Cluster CSV",
            data=csv_evaluasi,
            file_name="Evaluasi_KMeans.csv",
            mime="text/csv"
        )

else:

    st.info(
        "Silakan unggah dataset CSV terlebih dahulu "
        "untuk memulai analisis."
    )

    st.write(
        """
        **Parameter yang digunakan:**
        - Temperatur (Temp)
        - Dissolved Oxygen (D.O.)
        - pH
        - Conductivity
        - Biochemical Oxygen Demand (B.O.D.)
        - Nitrat dan Nitrit
        """
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Aplikasi Penelitian - Pengelompokan Kualitas Air Sungai "
    "Menggunakan Algoritma K-Means"
)
