import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
from pathlib import Path
import os
import zipfile
import io

st.set_page_config(
    page_title="WDI Analytics Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATASET_SLUG = "hn4ever/world-development-indicators-by-countries"

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e8edf4;
        padding: 16px; border-radius: 12px;
    }
    .main-title {font-size: 2rem; font-weight: 800; color: #17324d;}
    .sub-title {color: #63758a; margin-top: -8px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🌍 World Development Indicators</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Dashboard eksplorasi dan analisis data pembangunan dunia</div>', unsafe_allow_html=True)
st.write("")

# ---------- DATA LOADING ----------
def read_csv_file(file_obj, filename):
    name = filename.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(file_obj) as z:
            csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError("File ZIP tidak berisi CSV.")
            frames = {}
            for n in csv_names:
                with z.open(n) as f:
                    key = Path(n).stem.lower()
                    frames[key] = pd.read_csv(f, low_memory=False)
            return frames
    return {Path(filename).stem.lower(): pd.read_csv(file_obj, low_memory=False)}

def load_kaggle_dataset():
    # KaggleHub memakai kredensial Kaggle yang tersedia pada environment.
    dataset_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
    csv_files = sorted(list(dataset_dir.rglob("*.csv")) + list(dataset_dir.rglob("*.csv.zip")))
    if not csv_files:
        raise FileNotFoundError("Tidak ditemukan file CSV pada dataset Kaggle.")
    tables = {}
    for file_path in csv_files:
        try:
            key = file_path.name.lower().replace(".csv.zip", "").replace(".csv", "")
            if file_path.name.lower().endswith(".zip"):
                with zipfile.ZipFile(file_path) as z:
                    names = [n for n in z.namelist() if n.lower().endswith(".csv")]
                    for n in names:
                        with z.open(n) as f:
                            tables[Path(n).stem.lower()] = pd.read_csv(f, low_memory=False)
            else:
                tables[key] = pd.read_csv(file_path, low_memory=False)
        except Exception as exc:
            st.warning(f"Gagal membaca {file_path.name}: {exc}")
    if not tables:
        raise ValueError("Tidak ada tabel yang berhasil dibaca.")
    return tables

def prepare_numeric(frame):
    result = frame.copy()
    for col in result.columns:
        if result[col].dtype == "object":
            converted = pd.to_numeric(result[col], errors="coerce")
            non_null = result[col].notna().sum()
            if non_null > 0 and converted.notna().sum() / non_null >= 0.8:
                result[col] = converted
    return result

def select_main_table(tables):
    candidates = [name for name in tables if "indicator" in name]
    key = max(candidates, key=lambda n: len(tables[n])) if candidates else max(tables, key=lambda n: len(tables[n]))
    return key, tables[key].copy()

# Sidebar: source
st.sidebar.header("📂 Sumber Data")
st.sidebar.caption("Pilih dataset dari Kaggle atau unggah file CSV/ZIP.")
source_choice = st.sidebar.radio("Metode input", ["Unggah CSV/ZIP", "Unduh dari Kaggle"])

tables = {}
if source_choice == "Unggah CSV/ZIP":
    uploaded = st.sidebar.file_uploader("Pilih file CSV atau ZIP", type=["csv", "zip"])
    if uploaded is not None:
        try:
            tables = read_csv_file(uploaded, uploaded.name)
            st.sidebar.success(f"{len(tables)} tabel berhasil dibaca.")
        except Exception as exc:
            st.sidebar.error(f"Gagal membaca file: {exc}")
else:
    if st.sidebar.button("⬇️ Unduh dataset Kaggle", use_container_width=True):
        with st.spinner("Mengunduh dataset dari Kaggle..."):
            try:
                tables = load_kaggle_dataset()
                st.session_state["wdi_tables"] = tables
                st.sidebar.success("Dataset berhasil diunduh.")
            except Exception as exc:
                st.sidebar.error("Pengunduhan gagal. Pastikan Kaggle API token sudah dikonfigurasi.")
                st.sidebar.caption(str(exc))
    if "wdi_tables" in st.session_state:
        tables = st.session_state["wdi_tables"]

if not tables:
    st.info("👈 Silakan unggah file CSV/ZIP di sidebar atau unduh dataset dari Kaggle untuk memulai analisis.")
    with st.expander("Cara mengaktifkan unduhan Kaggle"):
        st.markdown("""
        1. Masuk ke akun Kaggle dan buat **Kaggle API Token**.
        2. Simpan file `kaggle.json` pada lokasi konfigurasi Kaggle, atau atur variabel environment `KAGGLE_USERNAME` dan `KAGGLE_KEY`.
        3. Jalankan ulang aplikasi dan pilih **Unduh dari Kaggle**.

        Dataset: [World Development Indicators by Countries](https://www.kaggle.com/datasets/hn4ever/world-development-indicators-by-countries)
        """)
    st.stop()

# Choose table
default_key, _ = select_main_table(tables)
table_key = st.sidebar.selectbox("Pilih tabel yang dianalisis", list(tables.keys()),
                                 index=list(tables.keys()).index(default_key))
df = tables[table_key].copy()
df_clean = prepare_numeric(df)
numeric_cols = df_clean.select_dtypes(include="number").columns.tolist()
object_cols = df_clean.select_dtypes(include=["object", "category"]).columns.tolist()

# Sidebar filters: optional country-like column and search
st.sidebar.divider()
st.sidebar.subheader("🔎 Filter Data")
country_candidates = [c for c in df.columns if any(x in c.lower() for x in ["country", "economy", "nation"])]
filtered = df.copy()
if country_candidates:
    country_col = st.sidebar.selectbox("Kolom negara/wilayah", ["Semua"] + country_candidates)
    if country_col != "Semua":
        vals = sorted(filtered[country_col].dropna().astype(str).unique().tolist())
        chosen = st.sidebar.multiselect("Pilih negara/wilayah", vals)
        if chosen:
            filtered = filtered[filtered[country_col].astype(str).isin(chosen)]

search_text = st.sidebar.text_input("Cari teks pada seluruh kolom")
if search_text:
    mask = filtered.astype(str).apply(lambda col: col.str.contains(search_text, case=False, na=False)).any(axis=1)
    filtered = filtered[mask]

filtered_clean = prepare_numeric(filtered)

# Navigation
page = st.sidebar.radio("Navigasi", [
    "🏠 Ringkasan", "📋 Data", "📊 Statistik", "🧹 Kualitas Data", "📈 Visualisasi"
])

st.caption(f"Tabel aktif: **{table_key}** · Data setelah filter: **{len(filtered):,} baris** dari {len(df):,} baris")

if page == "🏠 Ringkasan":
    st.subheader("Ringkasan Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Baris", f"{len(df):,}")
    c2.metric("Jumlah Kolom", f"{df.shape[1]:,}")
    c3.metric("Data Duplikat", f"{int(df.duplicated().sum()):,}")
    c4.metric("Total Nilai Kosong", f"{int(df.isna().sum().sum()):,}")

    c5, c6, c7 = st.columns(3)
    c5.metric("Kolom Numerik", f"{len(numeric_cols):,}")
    c6.metric("Kolom Kategorikal", f"{len(object_cols):,}")
    c7.metric("Baris Setelah Filter", f"{len(filtered):,}")

    st.subheader("Pratinjau Data")
    st.dataframe(filtered.head(10), use_container_width=True)
    st.subheader("Informasi Kolom")
    info_df = pd.DataFrame({
        "Nama Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str).values,
        "Nilai Terisi": df.notna().sum().values,
        "Nilai Kosong": df.isna().sum().values,
        "Nilai Unik": [df[c].nunique(dropna=True) for c in df.columns]
    })
    st.dataframe(info_df, use_container_width=True, hide_index=True)

elif page == "📋 Data":
    st.subheader("Eksplorasi Data")
    st.write("Gunakan filter di sidebar untuk mempersempit data yang ditampilkan.")
    st.dataframe(filtered, use_container_width=True, height=520)
    csv_bytes = filtered.to_csv(index=False).encode("utf-8-sig")
    st.download_button("⬇️ Download data hasil filter (CSV)", csv_bytes,
                       file_name="wdi_data_filtered.csv", mime="text/csv")

elif page == "📊 Statistik":
    st.subheader("Statistik Deskriptif")
    if numeric_cols:
        st.dataframe(filtered_clean[numeric_cols].describe().T, use_container_width=True)
        st.subheader("Statistik Kolom Kategorikal")
        if object_cols:
            cat_stats = pd.DataFrame({
                "Kolom": object_cols,
                "Jumlah Nilai Unik": [filtered[c].nunique(dropna=True) for c in object_cols],
                "Nilai Kosong": [filtered[c].isna().sum() for c in object_cols]
            })
            st.dataframe(cat_stats, use_container_width=True, hide_index=True)
    else:
        st.warning("Tidak ada kolom numerik yang terdeteksi.")

elif page == "🧹 Kualitas Data":
    st.subheader("Pemeriksaan Kualitas Data")
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    c1, c2 = st.columns(2)
    c1.metric("Total Missing Values", f"{int(df.isna().sum().sum()):,}")
    c2.metric("Jumlah Baris Duplikat", f"{int(df.duplicated().sum()):,}")
    st.markdown("**Missing values per kolom**")
    if len(missing):
        missing_df = missing.rename("Jumlah Kosong").to_frame()
        missing_df["Persentase (%)"] = (missing_df["Jumlah Kosong"] / len(df) * 100).round(2)
        st.dataframe(missing_df, use_container_width=True)
        fig, ax = plt.subplots(figsize=(10, max(3, min(8, len(missing_df) * 0.35))))
        missing_df["Jumlah Kosong"].sort_values().plot(kind="barh", ax=ax)
        ax.set_xlabel("Jumlah nilai kosong")
        ax.set_ylabel("Kolom")
        ax.set_title("Missing Values per Kolom")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.success("Tidak ditemukan nilai kosong.")
    st.markdown("**Pemeriksaan duplikat**")
    st.write(f"Jumlah baris duplikat: **{int(df.duplicated().sum()):,}**")
    if st.checkbox("Tampilkan baris duplikat"):
        st.dataframe(df[df.duplicated(keep=False)], use_container_width=True)

elif page == "📈 Visualisasi":
    st.subheader("Visualisasi Data")
    if not numeric_cols:
        st.warning("Tidak ada kolom numerik untuk divisualisasikan.")
    else:
        st.markdown("#### Distribusi Variabel Numerik")
        selected_col = st.selectbox("Pilih variabel", numeric_cols)
        values = filtered_clean[selected_col].dropna()
        if len(values):
            fig, ax = plt.subplots(figsize=(10, 4.5))
            sns.histplot(values, bins=30, kde=True, ax=ax)
            ax.set_title(f"Distribusi {selected_col}")
            ax.set_xlabel(selected_col)
            ax.set_ylabel("Frekuensi")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Tidak ada nilai yang tersedia untuk variabel ini setelah filter.")

        st.divider()
        st.markdown("#### Korelasi Antarvariabel Numerik")
        if len(numeric_cols) >= 2:
            max_cols = min(25, len(numeric_cols))
            selected_corr_cols = st.multiselect(
                "Pilih kolom untuk korelasi (maksimal 25)",
                numeric_cols,
                default=numeric_cols[:min(10, len(numeric_cols))]
            )
            selected_corr_cols = selected_corr_cols[:25]
            if len(selected_corr_cols) >= 2:
                corr = filtered_clean[selected_corr_cols].corr(numeric_only=True)
                fig, ax = plt.subplots(figsize=(max(8, len(selected_corr_cols) * 0.65),
                                                max(5, len(selected_corr_cols) * 0.5)))
                sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
                ax.set_title("Korelasi Antarvariabel Numerik")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Pilih minimal dua kolom numerik.")
        else:
            st.info("Diperlukan minimal dua kolom numerik untuk membuat heatmap korelasi.")

st.sidebar.divider()
st.sidebar.caption("WDI Analytics · Dibangun dengan Streamlit, Pandas, Matplotlib, dan Seaborn")
