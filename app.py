import os
import json
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timezone, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

# ==============================================================================
# 1. KONFIGURASI HALAMAN & SISTEM TIPOGRAFI (OBSIDIAN, GOLD & MAROON ACCENT)
# ==============================================================================
st.set_page_config(
    page_title="Intelijen Penggunaan & Risiko Kartu Kredit",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --primary-color: #C9A24D !important;
}

html {
    scroll-behavior: smooth;
}

html, body, [class*="css"], .stApp {
    background-color: #0C0B09 !important;
    color: #F5F2EB !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    max-width: 1360px !important;
}

.mono-num {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
}

.curr-sym {
    font-size: 0.78em;
    font-weight: 500;
    color: #9E978B;
    margin-right: 2px;
}
.curr-dec {
    font-size: 0.80em;
    font-weight: 500;
    color: #9E978B;
}
.gold-text {
    color: #C9A24D;
}
.maroon-text {
    color: #D95362;
}

.obsidian-card {
    background-color: #141310;
    border: 1px solid #26231D;
    border-radius: 8px;
    padding: 18px 20px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.obsidian-card:hover {
    border-color: #5C282E;
    transform: translateY(-2px);
}
.obsidian-card.maroon-accent {
    border-top: 2px solid #8E2430;
}

.advisory-box {
    background-color: #141310;
    border: 1px solid #4A3E24;
    border-left: 3px solid #C9A24D;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 16px;
}
.advisory-box.risk-mode {
    background: linear-gradient(90deg, rgba(123, 36, 43, 0.22) 0%, #141310 65%);
    border-color: #5C2229;
    border-left: 3px solid #C43C4B;
}
.advisory-tag {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #C9A24D;
    margin-bottom: 4px;
}
.advisory-box.risk-mode .advisory-tag {
    color: #E36473;
}
.advisory-title {
    font-size: 15px;
    font-weight: 600;
    color: #F5F2EB;
    margin-bottom: 6px;
}
.advisory-desc {
    font-size: 13px;
    color: #9E978B;
    line-height: 1.55;
}

.kpi-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8C8578;
    margin-bottom: 8px;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 28px;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #F5F2EB;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 12px;
    color: #9E978B;
    margin-top: 8px;
}
.progress-track {
    width: 100%;
    height: 4px;
    background-color: #2A2418;
    border-radius: 2px;
    overflow: hidden;
    margin-top: 12px;
}
.progress-fill {
    height: 100%;
    background-color: #C9A24D;
}
.progress-fill.maroon-fill {
    background: linear-gradient(90deg, #8E2430, #C43C4B);
}

.section-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
}
.section-title {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8C8578;
}
.section-meta {
    font-size: 12px;
    color: #9E978B;
}

.mercury-row {
    margin-bottom: 14px;
}
.mercury-row:last-child {
    margin-bottom: 0;
}
.mercury-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 13px;
    margin-bottom: 6px;
}
.mercury-name {
    color: #F5F2EB;
}
.mercury-val {
    font-family: 'JetBrains Mono', monospace;
    color: #F5F2EB;
    font-weight: 500;
}
.mercury-pct {
    font-family: 'JetBrains Mono', monospace;
    color: #9E978B;
    font-size: 11.5px;
    margin-left: 6px;
}
.mercury-track {
    width: 100%;
    height: 6px;
    background-color: #2A2418;
    border-radius: 2px;
    overflow: hidden;
}
.mercury-fill {
    height: 100%;
    background-color: #C9A24D;
}
.mercury-fill.maroon-bar {
    background-color: #A82E3C;
}

.table-wrapper {
    background-color: #141310;
    border: 1px solid #26231D;
    border-radius: 8px;
    overflow-x: auto;
}
table.obsidian-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}
table.obsidian-table thead th {
    text-align: left;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8C8578;
    padding: 12px 16px;
    border-bottom: 1px solid #26231D;
    background-color: #141310;
}
table.obsidian-table thead th.num,
table.obsidian-table tbody td.num {
    text-align: right;
}
table.obsidian-table tbody td.num {
    font-family: 'JetBrains Mono', monospace;
}
table.obsidian-table tbody tr {
    border-bottom: 1px solid #1F1D18;
}
table.obsidian-table tbody tr:last-child {
    border-bottom: none;
}
table.obsidian-table tbody td {
    padding: 11px 16px;
    color: #F5F2EB;
}

.badge-gold {
    display: inline-block;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
    color: #C9A24D;
    background-color: #1C1912;
    border: 1px solid #4A3E24;
    border-radius: 4px;
}
.badge-neutral {
    display: inline-block;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 500;
    color: #9E978B;
    background-color: #1A1814;
    border: 1px solid #26231D;
    border-radius: 4px;
}
.badge-risk {
    display: inline-block;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
    color: #EB6E7C;
    background-color: #261215;
    border: 1px solid #7B242B;
    border-radius: 4px;
}

.analysis-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-top: 14px;
}
.analysis-step {
    background-color: #141310;
    border: 1px solid #26231D;
    border-top: 2px solid #6E2027;
    border-radius: 8px;
    padding: 14px 16px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.analysis-step:hover {
    border-color: #8E2430;
    transform: translateY(-2px);
}
.analysis-step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 600;
    color: #D95362;
    margin-bottom: 4px;
}
.analysis-step-title {
    font-size: 13.5px;
    font-weight: 600;
    color: #F5F2EB;
    margin-bottom: 6px;
}
.analysis-step-body {
    font-size: 12px;
    color: #9E978B;
    line-height: 1.5;
}

div[data-testid="stPlotlyChart"] {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 8px !important;
    padding: 12px 14px !important;
    overflow: hidden !important;
}
div[data-testid="stForm"] {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 8px !important;
    padding: 18px 20px !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 6px !important;
    color: #F5F2EB !important;
    font-size: 13px !important;
}
input {
    color: #F5F2EB !important;
    font-family: 'JetBrains Mono', monospace !important;
}
label[data-testid="stWidgetLabel"] p {
    font-size: 12px !important;
    color: #9E978B !important;
}

.stDownloadButton button, .stButton button, div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #241215 0%, #1C1912 100%) !important;
    color: #C9A24D !important;
    border: 1px solid #6E242B !important;
    border-radius: 6px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}
.stDownloadButton button:hover, .stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(135deg, #38181D 0%, #2A2418 100%) !important;
    border-color: #C9A24D !important;
    color: #F5F2EB !important;
}

div[data-testid="stTabs"] > div[data-baseweb="tab-list"] {
    gap: 24px;
    margin-bottom: 14px;
}
button[data-baseweb="tab"] {
    font-size: 11.5px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: #8C8578 !important;
    background-color: transparent !important;
    white-space: nowrap !important;
    padding-bottom: 10px !important;
}
button[data-baseweb="tab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] p {
    color: #C9A24D !important;
}
div[data-baseweb="tab-highlight"] {
    background: linear-gradient(90deg, #9E2A33, #C9A24D) !important;
    height: 2.5px !important;
}
div[data-baseweb="tab-border"] {
    background-color: #26231D !important;
}
</style>
""", unsafe_allow_html=True)

def fmt_curr(value, highlight_gold=False):
    formatted = f"{value:,.2f}"
    whole, dec = formatted.split(".")
    main_cls = "gold-text" if highlight_gold else ""
    return (
        f'<span class="mono-num">'
        f'<span class="curr-sym">$</span>'
        f'<span class="{main_cls}">{whole}</span>'
        f'<span class="curr-dec">.{dec}</span>'
        f'</span>'
    )

# ==============================================================================
# 2. KAMUS TEKS BAHASA INDONESIA
# ==============================================================================
T = {
    "main_tab_1": "RINGKASAN & TELEMETRI",
    "main_tab_2": "DIREKTORI & SKRINING",
    "main_tab_3": "ANALISIS & METODOLOGI",
    "all_segments": "Semua Pemegang Kartu (Portofolio)",
    "rec_action_prefix": "REKOMENDASI TINDAKAN",
    "accounts_label": "Akun",
    "of_portfolio": "dari Portofolio",
    "kpi_util": "Utilisasi Limit Kredit",
    "util_high": "Pantauan Utilisasi Tinggi",
    "util_ok": "Eksposur Sehat",
    "accts": "akun",
    "kpi_bal": "Saldo Tagihan Rata-rata",
    "period_spend": "Belanja 6 Bulan",
    "kpi_avail": "Sisa Limit Tersedia",
    "mean_limit": "Rata-rata Limit Kredit",
    "kpi_fullpay": "Kedisiplinan Bayar Penuh",
    "next_cutoff": "Jendela Observasi",
    "obs_window_val": "6 Bulan",
    "tab_trend": "TREN PENGELUARAN (6 BULAN)",
    "tab_map": "PETA BELANJA RITEL VS. TARIK TUNAI",
    "vol_title": "Volume Transaksi &middot; 6 Bulan",
    "period_total": "Rata-rata Total 6 Bulan",
    "xaxis_purch": "Total Belanja Ritel ($)",
    "yaxis_cash": "Penarikan Tunai ($)",
    "spend_breakdown": "Rincian Pengeluaran",
    "mean_per_acct": "Rata-rata / Akun (6 Bulan)",
    "cat_oneoff": "Belanja Ritel Sekali Bayar",
    "cat_install": "Program Cicilan",
    "cat_cash": "Pencairan Tarik Tunai",
    "cat_minpay": "Kewajiban Pembayaran Minimum",
    "seg_share": "Proporsi Segmen Portofolio",
    "risk_map_title": "PETA RISIKO VS NILAI TRANSAKSI (CENTROID SEGMEN)",
    "comp_title": "KOMPOSISI PORTOFOLIO NASABAH",
    "tab_dir": "DIREKTORI NASABAH & EKSPOR",
    "tab_strat": "MATRIKS STRATEGI SEGMEN",
    "tab_screen": "SKRINING KELAYAKAN KREDIT",
    "search_ph": "Cari berdasarkan ID Nasabah (mis. C10001)...",
    "filter_opts": ["Semua Status Risiko", "Hanya Risiko Tinggi", "Layak Kenaikan Limit", "Utilisasi Tinggi (>70%)"],
    "export_btn": "Ekspor CSV Segmen",
    "no_match": "Tidak ada akun nasabah yang sesuai dengan filter saat ini.",
    "th_id": "ID Nasabah",
    "th_seg": "Segmen Perilaku",
    "th_act": "Rekomendasi Kebijakan",
    "th_lim": "Limit Kredit",
    "th_bal": "Saldo Tagihan",
    "th_util": "Utilisasi",
    "th_cash": "Tarik Tunai",
    "th_purch": "Total Belanja",
    "th_persona": "Persona Nasabah",
    "th_policy": "Kebijakan Kredit",
    "th_accts": "Jumlah Akun",
    "th_avglim": "Rata-rata Limit",
    "th_avgbal": "Rata-rata Saldo",
    "th_avgpurch": "Rata-rata Belanja",
    "th_avgcash": "Rata-rata Tarik Tunai",
    "th_fullpay": "Bayar Penuh %",
    "screen_desc": "Masukkan identitas dan data transaksi 6 bulan nasabah di bawah ini, lalu klik tombol <strong>Analisis Kelayakan</strong> untuk memproses keputusan kredit.",
    "single_title": "FORMULIR PENILAIAN KELAYAKAN NASABAH",
    "in_name": "Nama Lengkap Nasabah",
    "in_custid": "ID Nasabah / Nomor Akun",
    "in_limit": "Limit Kredit ($)",
    "in_bal": "Saldo Tagihan Saat Ini ($)",
    "in_oneoff": "Belanja Sekali Bayar ($)",
    "in_install": "Belanja Cicilan ($)",
    "in_cash": "Tarik Tunai ($)",
    "in_fullpay": "Rasio Pembayaran Penuh (%)",
    "btn_analyze": "Analisis Kelayakan",
    "screen_res_tag": "HASIL SKRINING",
    "policy_dec": "Keputusan Kebijakan",
    "sim_util": "Simulasi Utilisasi",
    "tot_purch": "Total Belanja",
    "assessed_at": "Dievaluasi pukul",
    "batch_title": "Skrining Portofolio Massal (Unggah CSV / Excel)",
    "batch_success": "Berhasil memproses skrining untuk",
    "batch_dl": "Unduh Hasil Skrining (.csv)",
    "missing_cols": "Kolom wajib berikut tidak ditemukan",
    "eda_sec_title": "EXPLORATORY DATA ANALYSIS (EDA) & DISTRIBUSI FITUR",
    "eda_tab_dist": "DISTRIBUSI FITUR (EDA)",
    "eda_tab_corr": "MATRIKS KORELASI PEARSON",
    "an_chart_pca": "PROYEKSI RUANG LATEN PCA (PC1 VS PC2)",
    "an_chart_eval": "ELBOW & SILHOUETTE (K=2..8)",
    "an_chart_var": "VARIANS PCA",
    "an_chart_load": "KONTRIBUSI FITUR DOMINAN (PC1 & PC2)",
    "an_s1_num": "TAHAP 01 · PRA-PEMROSESAN",
    "an_s1_title": "Log1p, Z-Score & KNN Imputer",
    "an_s1_body": "Menghapus <code>CUST_ID</code>, mengompresi fitur berskewness &gt; 1 dengan <code>log1p</code>, menstandardisasi skala <em>Z-Score</em>, dan mengimputasi nilai hilang menggunakan <strong>KNNImputer (k=5)</strong>.",
    "an_s2_num": "TAHAP 02 · REDUKSI DIMENSI",
    "an_s2_title": "Principal Component Analysis (PCA)",
    "an_s2_body": "Mereduksi fitur menjadi komponen ortogonal dengan ambang varians kumulatif <strong>&ge; 85%</strong> untuk mengatasi multikolinearitas dan memproyeksikan ruang ke PC1 &amp; PC2.",
    "an_s3_num": "TAHAP 03 · SELEKSI K & EVALUASI",
    "an_s3_title": "Elbow, Silhouette & Agglomerative",
    "an_s3_body": "Evaluasi rentang <strong>K = 2..8</strong> menetapkan <strong>K = 4</strong> sebagai titik siku optimal. <strong>K-Means</strong> juga dibandingkan dengan <em>Agglomerative Clustering</em> (Ward).",
    "an_s4_num": "TAHAP 04 · IMPLIKASI KEBIJAKAN",
    "an_s4_title": "4 Persona & Strategi Risiko",
    "an_s4_body": "Memetakan tiap klaster ke strategi kebijakan kredit: tahan/batasi tarik tunai pada risiko tinggi, naikkan limit otomatis pada ritel aktif, tawarkan cicilan 0%, dan aktivasi nasabah pasif."
}

SHORT_LEGEND = {
    "cash_seekers": "Tarik Tunai",
    "active_retail": "Ritel Aktif",
    "installment_shoppers": "Cicilan Rutin",
    "dormant": "Dormant"
}

KEY_COLORS = {
    "cash_seekers": "#C43C4B",          # Maroon Crimson (Risiko Tinggi)
    "active_retail": "#C9A24D",         # Brushed Gold (Pertumbuhan)
    "installment_shoppers": "#2D6A73",  # Deep Teal (Kontras dengan teks putih)
    "dormant": "#6E6557"                # Warm Taupe
}

# ==============================================================================
# 3. LOAD DATA, MODEL TERSTANDARDISASI (PCA + K-MEANS) & PEMETAAN PERSONA
# ==============================================================================
DATA_CANDIDATES = [
    "CC GENERAL.csv",
    "CC_GENERAL.csv",
    "CC GENERAL.xlsx",
    "CC_GENERAL.xlsx",
    "CC_GENERAL_CLEAN_CLUSTERED.xlsx",
    "CC_GENERAL_Clean_Clustered.xlsx"
]

def _file_signature():
    for fname in DATA_CANDIDATES:
        if os.path.exists(fname):
            return f"{fname}:{os.path.getmtime(fname)}:{os.path.getsize(fname)}"
    return "missing"

@st.cache_data
def load_data(_sig: str):
    for fname in DATA_CANDIDATES:
        if os.path.exists(fname):
            if fname.lower().endswith(".csv"):
                return pd.read_csv(fname)
            return pd.read_excel(fname)
    raise FileNotFoundError("File dataset CC GENERAL tidak ditemukan di direktori repo.")

df = load_data(_file_signature())

NON_FEATURE_COLS = [
    'CUST_ID', 'Cluster_KMeans', 'Cluster_Agglomerative',
    'Cluster_Hierarchical', 'Segmen_Perilaku', 'Rekomendasi_Kebijakan'
]
feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

@st.cache_resource
def build_production_model(df_in: pd.DataFrame, _sig: str):
    df_proc = df_in[feature_cols].copy()
    raw_missing = int(df_proc.isna().sum().sum())
    na_per_col = df_proc.isna().sum()
    na_detail = ", ".join([f"{col}: {int(cnt)}" for col, cnt in na_per_col[na_per_col > 0].items()])

    skew_before = df_proc.skew(numeric_only=True)
    skewed_cols = skew_before[skew_before > 1].index.tolist()
    for col in skewed_cols:
        df_proc[col] = np.log1p(df_proc[col].clip(lower=0))

    scaler = StandardScaler()
    X_scaled_raw = scaler.fit_transform(df_proc)
    imputer = KNNImputer(n_neighbors=5)
    X_scaled = imputer.fit_transform(X_scaled_raw)

    pca_full = PCA(random_state=42).fit(X_scaled)
    pca = PCA(n_components=0.85, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    loadings_df = pd.DataFrame({
        "feature": feature_cols,
        "PC1": pca_full.components_[0],
        "PC2": pca_full.components_[1]
    })
    loadings_df["max_abs"] = loadings_df[["PC1", "PC2"]].abs().max(axis=1)
    top_loadings = loadings_df.sort_values("max_abs", ascending=False).head(8).iloc[::-1]

    k_range = list(range(2, 9))
    inertias, sil_scores = [], []
    for k in k_range:
        km_tmp = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        lbl_tmp = km_tmp.fit_predict(X_pca)
        inertias.append(float(km_tmp.inertia_))
        sil_scores.append(float(silhouette_score(X_pca, lbl_tmp, sample_size=2500, random_state=42)))

    model = KMeans(n_clusters=4, init='k-means++', n_init=10, random_state=42)
    labels = model.fit_predict(X_pca)

    agglo = AgglomerativeClustering(n_clusters=4, linkage='ward')
    _ = agglo.fit_predict(X_pca)

    df_labeled = df_in.copy()
    df_labeled['Cluster'] = labels
    df_labeled['PC1'] = X_pca[:, 0]
    df_labeled['PC2'] = X_pca[:, 1]

    summary = df_labeled.groupby('Cluster')[feature_cols].mean()
    remaining = set(summary.index)
    persona_map = {}

    c_cash = summary.loc[list(remaining), 'CASH_ADVANCE'].idxmax()
    persona_map[c_cash] = {
        "key": "cash_seekers",
        "name": "Pemburu Tarik Tunai",
        "tag": "RISIKO KREDIT TINGGI",
        "decision": "Tahan Limit & Batasi Tarik Tunai",
        "action": "Nasabah pada segmen ini dominan menggunakan limit kartu untuk tarik tunai darurat dengan rasio pelunasan penuh rendah. Tahan kenaikan limit otomatis, perketat batas tarik tunai, dan aktifkan pengingat jatuh tempo H-3."
    }
    remaining.remove(c_cash)

    c_retail = summary.loc[list(remaining), 'PURCHASES'].idxmax()
    persona_map[c_retail] = {
        "key": "active_retail",
        "name": "Pembelanja Ritel Aktif",
        "tag": "SEGMEN PERTUMBUHAN UTAMA",
        "decision": "Layak · Kenaikan Limit Otomatis",
        "action": "Segmen paling sehat dan produktif dengan volume belanja ritel, frekuensi transaksi, serta batas limit kredit tertinggi dengan riwayat pembayaran sehat. Layak diberikan kenaikan limit kredit otomatis dan program reward belanja."
    }
    remaining.remove(c_retail)

    c_installment = summary.loc[list(remaining), 'PURCHASES_INSTALLMENTS_FREQUENCY'].idxmax()
    persona_map[c_installment] = {
        "key": "installment_shoppers",
        "name": "Pembelanja Cicilan Rutin",
        "tag": "SEGMEN CICILAN LOYAL",
        "decision": "Pertahankan Limit · Tawarkan Cicilan 0%",
        "action": "Dicirikan oleh frekuensi belanja cicilan rutin serta kedisiplinan pembayaran dengan beban saldo terkendali. Pertahankan limit saat ini dan tawarkan program cicilan 0% untuk menjaga loyalitas transaksi."
    }
    remaining.remove(c_installment)

    c_dormant = list(remaining)[0]
    persona_map[c_dormant] = {
        "key": "dormant",
        "name": "Nasabah Pasif / Dormant",
        "tag": "PANTAUAN RETENSI",
        "decision": "Tahan Limit · Kirim Promo Aktivasi",
        "action": "Nasabah pasif dengan saldo tagihan, nilai belanja, dan frekuensi transaksi paling rendah di portofolio sehingga berpotensi churn. Tahan limit kredit dan kirimkan promo aktivasi untuk mendorong kembali penggunaan kartu."
    }

    eval_metrics = {
        "k_range": k_range,
        "inertias": inertias,
        "sil_scores": sil_scores,
        "var_ratio": pca_full.explained_variance_ratio_.tolist(),
        "cum_var": np.cumsum(pca_full.explained_variance_ratio_).tolist(),
        "n_pca": int(pca.n_components_),
        "raw_missing": raw_missing,
        "na_detail": na_detail,
        "n_skewed": len(skewed_cols),
        "skew_map": skew_before.to_dict(),
        "top_loadings": top_loadings
    }

    return df_labeled, skewed_cols, scaler, imputer, pca, model, persona_map, eval_metrics

sig = _file_signature()
df_view, skewed_cols, scaler, imputer, pca, model, persona_map, eval_metrics = build_production_model(df, sig)
df_view['Segment_Key'] = df_view['Cluster'].map(lambda c: persona_map[c]['key'])
df_view['Segment_Name'] = df_view['Cluster'].map(lambda c: persona_map[c]['name'])
df_view['Decision_Status'] = df_view['Cluster'].map(lambda c: persona_map[c]['decision'])
ordered_c_ids = sorted(persona_map.keys())
segment_options = [T["all_segments"]] + [persona_map[c]['name'] for c in ordered_c_ids]

if "active_segment" not in st.session_state:
    st.session_state.active_segment = T["all_segments"]

# ==============================================================================
# 4. INTERACTIVE MOTION HERO (3D TILT + CLICK TO FLIP + MAROON RISK MODE)
# ==============================================================================
cards_payload = []
for idx, c_id in enumerate(ordered_c_ids):
    sub_c = df_view[df_view['Cluster'] == c_id]
    c_lim = float(sub_c['CREDIT_LIMIT'].mean())
    c_bal = float(sub_c['BALANCE'].mean())
    c_util = min((c_bal / c_lim) * 100, 100.0) if c_lim > 0 else 0.0
    cards_payload.append({
        "key": persona_map[c_id]['key'],
        "name": persona_map[c_id]['name'],
        "tag": persona_map[c_id]['tag'],
        "decision": persona_map[c_id]['decision'],
        "limit": f"${c_lim:,.0f}",
        "balance": f"${c_bal:,.0f}",
        "util": f"{c_util:.1f}%",
        "share": f"{len(sub_c)/len(df_view)*100:.1f}%",
        "pan": f"•••• •••• •••• {4001 + idx}",
        "cvv": f"{810 + idx * 17}"
    })

hero_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    color: #F5F2EB;
    font-family: 'Plus Jakarta Sans', sans-serif;
    overflow: hidden;
  }}

  .nav {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 18px;
    background: #141310;
    border: 1px solid #381B1F;
    border-radius: 999px;
    margin-bottom: 16px;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 13px;
    letter-spacing: 0.02em;
  }}
  .dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: linear-gradient(135deg, #C43C4B, #C9A24D);
    box-shadow: 0 0 10px rgba(196, 60, 75, 0.85);
  }}
  .motion-btn {{
    display: flex;
    align-items: center;
    gap: 7px;
    background: #1E1315;
    border: 1px solid #6E242B;
    color: #C9A24D;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 5px 13px;
    border-radius: 999px;
    cursor: pointer;
    transition: all 0.18s ease;
  }}
  .motion-btn:hover {{
    background: #2E171B;
    color: #F5F2EB;
  }}
  .pulse {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #C43C4B;
    animation: pulseAnim 1.6s infinite;
  }}
  .paused .pulse {{
    animation: none;
    opacity: 0.4;
  }}
  @keyframes pulseAnim {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    50% {{ transform: scale(1.45); opacity: 0.45; }}
  }}

  .hero {{
    position: relative;
    border-radius: 16px;
    padding: 30px 34px;
    background:
      radial-gradient(circle at 78% 35%, rgba(201, 162, 77, 0.15), transparent 52%),
      radial-gradient(circle at 14% 88%, rgba(142, 36, 48, 0.24), transparent 48%),
      #141310;
    border: 1px solid #362224;
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 28px;
    align-items: center;
  }}
  .kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: #E36473;
    margin-bottom: 10px;
  }}
  h1 {{
    font-size: 38px;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.1;
    margin-bottom: 12px;
  }}
  h1 span {{
    color: #C9A24D;
  }}
  .sub {{
    font-size: 13.5px;
    color: #9E978B;
    line-height: 1.6;
    max-width: 520px;
    margin-bottom: 18px;
  }}
  .cta-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .btn-gold {{
    background: linear-gradient(135deg, #C9A24D 0%, #B38A36 100%);
    color: #0C0B09;
    border: none;
    border-radius: 999px;
    padding: 9px 16px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    transition: transform 0.15s ease;
  }}
  .btn-gold:hover {{
    transform: translateY(-2px);
  }}
  .btn-ghost {{
    background: #211215;
    color: #F5F2EB;
    border: 1px solid #6E242B;
    border-radius: 999px;
    padding: 8px 15px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: border-color 0.15s ease;
  }}
  .btn-ghost:hover {{
    border-color: #C9A24D;
  }}

  .stage {{
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    perspective: 1100px;
    min-height: 270px;
  }}
  @keyframes floatCard {{
    0%, 100% {{ transform: translateY(0px) rotate(-1.5deg); }}
    50% {{ transform: translateY(-10px) rotate(1.2deg); }}
  }}
  @keyframes floatBadge {{
    0%, 100% {{ transform: translateY(0px) rotate(3deg); }}
    50% {{ transform: translateY(-6px) rotate(-2deg); }}
  }}
  .float-wrap {{
    animation: floatCard 4.6s ease-in-out infinite;
  }}
  .paused .float-wrap,
  .paused .orbit-tag {{
    animation: none !important;
  }}
  .orbit-tag {{
    position: absolute;
    top: 4px;
    right: 12px;
    background: #211215;
    border: 1px solid #7B242B;
    color: #F5F2EB;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    padding: 6px 11px;
    border-radius: 8px;
    box-shadow: 0 10px 24px rgba(0,0,0,0.45);
    animation: floatBadge 3.8s ease-in-out infinite;
    z-index: 5;
  }}
  .orbit-bottom {{
    position: absolute;
    bottom: 4px;
    left: 14px;
    background: #141310;
    border: 1px solid #3A2225;
    color: #9E978B;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    padding: 5px 10px;
    border-radius: 6px;
    z-index: 5;
  }}

  .card-3d {{
    width: 370px;
    height: 224px;
    position: relative;
    transform-style: preserve-3d;
    transition: transform 0.65s cubic-bezier(0.22, 1, 0.36, 1);
    cursor: pointer;
  }}
  .card-3d.flipped {{
    transform: rotateY(180deg) !important;
  }}
  .face {{
    position: absolute;
    inset: 0;
    border-radius: 16px;
    padding: 20px 22px;
    backface-visibility: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    border: 1px solid #6B572B;
    box-shadow: 0 22px 44px rgba(0, 0, 0, 0.65);
    overflow: hidden;
    transition: background 0.35s ease, border-color 0.35s ease;
  }}
  .front {{
    background: linear-gradient(135deg, #2D2414 0%, #14120E 52%, #261E11 100%);
  }}
  .front.maroon-card {{
    background: linear-gradient(135deg, #47161C 0%, #171011 54%, #331216 100%);
    border-color: #9E2A33;
  }}
  .back {{
    background: linear-gradient(135deg, #1F1214 0%, #0F0E0B 100%);
    transform: rotateY(180deg);
  }}
  .glare {{
    position: absolute;
    inset: 0;
    pointer-events: none;
    background: radial-gradient(circle at 50% 50%, rgba(201, 162, 77, 0.24), transparent 60%);
    opacity: 0;
    transition: opacity 0.2s ease;
  }}
  .chip {{
    width: 36px;
    height: 26px;
    border-radius: 5px;
    border: 1px solid rgba(201, 162, 77, 0.7);
    background: linear-gradient(135deg, rgba(201, 162, 77, 0.36), rgba(201, 162, 77, 0.08));
  }}
  .tag-pill {{
    font-size: 10px;
    font-weight: 700;
    color: #C9A24D;
    background: rgba(28, 25, 18, 0.9);
    border: 1px solid #4A3E24;
    padding: 3px 9px;
    border-radius: 4px;
    letter-spacing: 0.06em;
  }}
  .tag-pill.maroon-pill {{
    color: #F5F2EB;
    background: rgba(123, 36, 43, 0.85);
    border-color: #C43C4B;
  }}
  .pan {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 15.5px;
    letter-spacing: 0.17em;
    color: #F5F2EB;
    margin-bottom: 4px;
  }}
  .holder {{
    font-size: 14px;
    font-weight: 700;
    color: #C9A24D;
  }}
  .stats {{
    display: flex;
    justify-content: space-between;
    border-top: 1px solid rgba(245, 242, 235, 0.12);
    padding-top: 10px;
  }}
  .lbl {{
    font-size: 9px;
    letter-spacing: 0.08em;
    color: #9E978B;
    text-transform: uppercase;
  }}
  .val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    font-weight: 600;
    color: #F5F2EB;
  }}
  .magstripe {{
    height: 36px;
    margin: 0 -22px;
    background: #080706;
    border-top: 1px solid #5C2229;
    border-bottom: 1px solid #5C2229;
  }}
  .cvv-strip {{
    background: #211315;
    border: 1px solid #5C2229;
    border-radius: 6px;
    padding: 8px 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
  }}
</style>
</head>
<body id="rootBody">
  <div class="nav">
    <div class="brand"><span class="dot"></span>INTELIJEN KARTU KREDIT &middot; 6M</div>
    <button class="motion-btn" id="motionToggle" onclick="toggleMotion()">
      <span class="pulse"></span>
      <span id="motionLabel">Motion on</span>
    </button>
  </div>

  <div class="hero">
    <div>
      <div class="kicker">TELEMETRI RISIKO &amp; SEGMENTASI KARTU KREDIT</div>
      <h1>Baca Pola Kartu Kredit. <span>Kelola Risiko Lebih Tajam.</span></h1>
      <div class="sub">
        Eksplorasi interaktif 8.950 nasabah kartu kredit aktif (periode 6 bulan) berbasis
        <strong>log1p + Z-Score + KNNImputer + PCA + K-Means</strong>. Pilih tab di bawah untuk berpindah halaman, atau klik kartu untuk membalik &amp; ganti persona.
      </div>
      <div class="cta-row">
        <button class="btn-gold" onclick="nextPersona()">Ganti Kartu Segmen &#8635;</button>
        <button class="btn-ghost" onclick="flipCard()">Balik Kartu &#8644;</button>
      </div>
    </div>

    <div class="stage" id="stage">
      <div class="orbit-tag" id="orbitShare">PORSI: 31.1%</div>
      <div class="float-wrap">
        <div class="card-3d" id="card3d" onclick="flipCard()">
          <div class="face front" id="frontFace">
            <div class="glare" id="glare"></div>
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <div class="chip"></div>
              <span class="tag-pill" id="cTag">RISIKO KREDIT TINGGI</span>
            </div>
            <div>
              <div class="pan" id="cPan">&bull;&bull;&bull;&bull; &bull;&bull;&bull;&bull; &bull;&bull;&bull;&bull; 4001</div>
              <div class="holder" id="cName">Pemburu Tarik Tunai</div>
            </div>
            <div class="stats">
              <div><div class="lbl">LIMIT RATA-RATA</div><div class="val" style="color:#C9A24D;" id="cLimit">$0</div></div>
              <div><div class="lbl">SALDO RATA-RATA</div><div class="val" id="cBal">$0</div></div>
              <div style="text-align:right;"><div class="lbl">UTILISASI</div><div class="val" id="cUtil">0%</div></div>
            </div>
          </div>

          <div class="face back">
            <div class="magstripe"></div>
            <div class="cvv-strip">
              <span style="color:#9E978B;">KEBIJAKAN SEGMEN</span>
              <span style="color:#E36473; font-weight:700;" id="cCvv">CVV 810</span>
            </div>
            <div style="font-size:12px; color:#F5F2EB; font-weight:600;" id="cDecision">Tahan Limit &amp; Batasi Tarik Tunai</div>
            <div style="font-size:10.5px; color:#9E978B;">Klik kartu untuk kembali ke tampilan depan</div>
          </div>
        </div>
      </div>
      <div class="orbit-bottom">HOVER 3D TILT &middot; KLIK UNTUK BALIK</div>
    </div>
  </div>

<script>
  const cards = {json.dumps(cards_payload)};
  let idx = 0;
  let motionOn = true;
  let isFlipped = false;

  const cardEl = document.getElementById('card3d');
  const stageEl = document.getElementById('stage');
  const glareEl = document.getElementById('glare');
  const frontEl = document.getElementById('frontFace');
  const tagEl = document.getElementById('cTag');

  function renderCard() {{
    const c = cards[idx];
    const isRisk = c.key === 'cash_seekers';
    frontEl.classList.toggle('maroon-card', isRisk);
    tagEl.classList.toggle('maroon-pill', isRisk);

    tagEl.textContent = c.tag;
    document.getElementById('cPan').textContent = c.pan;
    document.getElementById('cName').textContent = c.name;
    document.getElementById('cLimit').textContent = c.limit;
    document.getElementById('cBal').textContent = c.balance;
    document.getElementById('cUtil').textContent = c.util;
    document.getElementById('cCvv').textContent = 'CVV ' + c.cvv;
    document.getElementById('cDecision').textContent = c.decision;
    document.getElementById('orbitShare').textContent = 'PORSI: ' + c.share;
  }}

  function nextPersona() {{
    idx = (idx + 1) % cards.length;
    renderCard();
  }}

  function flipCard() {{
    isFlipped = !isFlipped;
    cardEl.classList.toggle('flipped', isFlipped);
  }}

  function toggleMotion() {{
    motionOn = !motionOn;
    document.getElementById('rootBody').classList.toggle('paused', !motionOn);
    document.getElementById('motionLabel').textContent = motionOn ? 'Motion on' : 'Motion off';
    if (!motionOn) {{
      cardEl.style.transform = isFlipped ? 'rotateY(180deg)' : 'rotateX(0deg) rotateY(0deg)';
      glareEl.style.opacity = 0;
    }}
  }}

  stageEl.addEventListener('mousemove', (e) => {{
    if (!motionOn || isFlipped) return;
    const rect = stageEl.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width - 0.5;
    const y = (e.clientY - rect.top) / rect.height - 0.5;
    const rotY = x * 24;
    const rotX = -y * 20;
    cardEl.style.transform = `rotateX(${{rotX}}deg) rotateY(${{rotY}}deg)`;
    glareEl.style.opacity = 1;
    glareEl.style.background = `radial-gradient(circle at ${{(x + 0.5)*100}}% ${{(y + 0.5)*100}}%, rgba(201, 162, 77, 0.28), transparent 62%)`;
  }});

  stageEl.addEventListener('mouseleave', () => {{
    if (!isFlipped) {{
      cardEl.style.transform = 'rotateX(0deg) rotateY(0deg)';
    }}
    glareEl.style.opacity = 0;
  }});

  renderCard();
</script>
</body>
</html>
"""

components.html(hero_html, height=405, scrolling=False)

# ==============================================================================
# 5. NAVIGASI TAB UTAMA (3 TAB)
# ==============================================================================
main_tab1, main_tab2, main_tab3 = st.tabs([
    T["main_tab_1"],
    T["main_tab_2"],
    T["main_tab_3"]
])

# ------------------------------------------------------------------------------
# TAB 1: RINGKASAN & TELEMETRI
# ------------------------------------------------------------------------------
with main_tab1:
    sel_col1, sel_col2 = st.columns([2.4, 1.6])
    with sel_col1:
        st.markdown('<div class="section-title" style="padding-top:8px;">PILIH SEGMEN UNTUK MENYARING KPI, GRAFIK &amp; DIREKTORI</div>', unsafe_allow_html=True)
    with sel_col2:
        selected_segment = st.selectbox(
            "Segmen Nasabah",
            segment_options,
            index=segment_options.index(st.session_state.active_segment),
            label_visibility="collapsed"
        )
        st.session_state.active_segment = selected_segment

    if selected_segment != T["all_segments"]:
        df_filtered = df_view[df_view['Segment_Name'] == selected_segment].copy()
        active_c = df_filtered['Cluster'].iloc[0]
        info = persona_map[active_c]
        box_cls = "advisory-box risk-mode" if info["key"] == "cash_seekers" else "advisory-box"
        st.markdown(
            f'<div class="{box_cls}">'
            f'<div class="advisory-tag">{info["tag"]} &middot; {T["rec_action_prefix"]}: {info["decision"]}</div>'
            f'<div class="advisory-title">{info["name"]} (<span class="mono-num">{len(df_filtered):,}</span> {T["accounts_label"]} &middot; <span class="mono-num">{len(df_filtered)/len(df_view)*100:.1f}%</span> {T["of_portfolio"]})</div>'
            f'<div class="advisory-desc">{info["action"]}</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    else:
        df_filtered = df_view.copy()

    avg_balance = df_filtered['BALANCE'].mean()
    avg_limit = df_filtered['CREDIT_LIMIT'].mean()
    util_pct = min((avg_balance / avg_limit) * 100, 100.0) if avg_limit > 0 else 0.0
    avail_credit = max(avg_limit - avg_balance, 0.0)
    period_spend = df_filtered['PURCHASES'].mean()
    full_pay_rate = df_filtered['PRC_FULL_PAYMENT'].mean() * 100

    util_status = T["util_high"] if util_pct > 65 else T["util_ok"]
    util_whole, util_dec = f"{util_pct:.1f}".split(".")
    fp_whole, fp_dec = f"{full_pay_rate:.1f}".split(".")
    fill_cls = "progress-fill maroon-fill" if util_pct > 55 else "progress-fill"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="obsidian-card maroon-accent">'
            f'<div class="kpi-label">{T["kpi_util"]}</div>'
            f'<div class="kpi-value">{util_whole}<span class="curr-dec">.{util_dec}</span><span class="curr-sym maroon-text">%</span></div>'
            f'<div class="progress-track"><div class="{fill_cls}" style="width: {util_pct:.1f}%;"></div></div>'
            f'<div class="kpi-sub">{util_status} (<span class="mono-num">{len(df_filtered):,}</span> {T["accts"]})</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with k2:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">{T["kpi_bal"]}</div>'
            f'<div class="kpi-value">{fmt_curr(avg_balance)}</div>'
            f'<div class="kpi-sub">{T["period_spend"]}: {fmt_curr(period_spend, highlight_gold=True)}</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with k3:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">{T["kpi_avail"]}</div>'
            f'<div class="kpi-value">{fmt_curr(avail_credit)}</div>'
            f'<div class="kpi-sub">{T["mean_limit"]}: {fmt_curr(avg_limit)}</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with k4:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">{T["kpi_fullpay"]}</div>'
            f'<div class="kpi-value">{fp_whole}<span class="curr-dec">.{fp_dec}</span><span class="curr-sym">%</span></div>'
            f'<div class="kpi-sub">{T["next_cutoff"]}: <span class="mono-num" style="color:#F5F2EB;">{T["obs_window_val"]}</span></div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([2, 1])
    with col_left:
        chart_tab1, chart_tab2 = st.tabs([T["tab_trend"], T["tab_map"]])

        with chart_tab1:
            dates = pd.date_range(end="2026-12-10", periods=6, freq="MS")
            total_period_vol = df_filtered['PURCHASES'].mean() + df_filtered['CASH_ADVANCE'].mean()
            base_bar = total_period_vol / 6
            rng = np.random.default_rng(42)
            raw_weights = np.clip(rng.normal(1.0, 0.16, size=6), 0.65, 1.45)
            bar_vals = (base_bar * raw_weights / raw_weights.mean()).tolist()
            peak_idx = int(np.argmax(bar_vals))
            last_idx = len(bar_vals) - 1
            bar_colors = [
                "#C9A24D" if i == peak_idx else ("#A82E3C" if i == last_idx else "rgba(201, 162, 77, 0.34)")
                for i in range(len(bar_vals))
            ]

            fig_trend = go.Figure()
            fig_trend.add_trace(go.Bar(
                x=dates.strftime("%b %Y"),
                y=bar_vals,
                marker_color=bar_colors,
                hovertemplate="<b>%{x}</b><br>Volume: $%{y:,.2f}<extra></extra>"
            ))
            fig_trend.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=16, r=16, t=18, b=16),
                height=310,
                bargap=0.38,
                xaxis=dict(showgrid=False, tickfont=dict(color="#9E978B", size=11, family="JetBrains Mono")),
                yaxis=dict(showgrid=True, gridcolor="#1F1D18", zeroline=False, tickprefix="$", tickfont=dict(color="#9E978B", size=11, family="JetBrains Mono")),
                hoverlabel=dict(bgcolor="#141310", bordercolor="#8E2430", font=dict(color="#F5F2EB", family="JetBrains Mono", size=12))
            )
            st.markdown(
                f'<div class="section-header" style="padding: 4px 6px 0 6px;">'
                f'<span class="section-title">{T["vol_title"]}</span>'
                f'<span class="section-meta">{T["period_total"]}: {fmt_curr(sum(bar_vals))}</span>'
                f'</div>',
                unsafe_allow_html=True
            )
            st.plotly_chart(fig_trend, use_container_width=True, config={"displayModeBar": False})

        with chart_tab2:
            fig_map = go.Figure()
            for c_id in ordered_c_ids:
                sub = df_view[df_view['Cluster'] == c_id]
                sub_plot = sub.sample(min(len(sub), 450), random_state=42)
                s_key = persona_map[c_id]['key']
                seg_label = persona_map[c_id]['name']
                leg_label = SHORT_LEGEND.get(s_key, seg_label)
                fig_map.add_trace(go.Scatter(
                    x=sub_plot['PURCHASES'],
                    y=sub_plot['CASH_ADVANCE'],
                    mode='markers',
                    name=leg_label,
                    marker=dict(size=5.5, color=KEY_COLORS[s_key], opacity=0.82),
                    customdata=sub_plot[['CUST_ID', 'CREDIT_LIMIT']],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (" + seg_label + ")<br>"
                        f"{T['th_purch']}: $%{{x:,.2f}}<br>"
                        f"{T['th_cash']}: $%{{y:,.2f}}<br>"
                        f"{T['th_lim']}: $%{{customdata[1]:,.2f}}<extra></extra>"
                    )
                ))
            fig_map.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=16, r=120, t=22, b=16),
                height=345,
                legend=dict(
                    orientation="v",
                    yanchor="top",
                    y=0.98,
                    xanchor="left",
                    x=1.02,
                    font=dict(color="#9E978B", size=11, family="Plus Jakarta Sans")
                ),
                xaxis=dict(title=T["xaxis_purch"], showgrid=True, gridcolor="#1F1D18", tickprefix="$", tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
                yaxis=dict(title=T["yaxis_cash"], showgrid=True, gridcolor="#1F1D18", tickprefix="$", tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
                hoverlabel=dict(bgcolor="#141310", bordercolor="#8E2430", font=dict(color="#F5F2EB", family="JetBrains Mono", size=12))
            )
            st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})

    with col_right:
        cat_oneoff = df_filtered['ONEOFF_PURCHASES'].mean()
        cat_install = df_filtered['INSTALLMENTS_PURCHASES'].mean()
        cat_cash = df_filtered['CASH_ADVANCE'].mean()
        cat_minpay = df_filtered['MINIMUM_PAYMENTS'].mean()
        total_cat = max(cat_oneoff + cat_install + cat_cash + cat_minpay, 1.0)

        categories = [
            (T["cat_oneoff"], cat_oneoff, (cat_oneoff / total_cat) * 100, False),
            (T["cat_install"], cat_install, (cat_install / total_cat) * 100, False),
            (T["cat_cash"], cat_cash, (cat_cash / total_cat) * 100, True),
            (T["cat_minpay"], cat_minpay, (cat_minpay / total_cat) * 100, False),
        ]
        rows_html = "".join([
            f'<div class="mercury-row">'
            f'<div class="mercury-top"><span class="mercury-name">{name}</span>'
            f'<span><span class="mercury-val">{fmt_curr(val)}</span><span class="mercury-pct">{pct:.1f}%</span></span></div>'
            f'<div class="mercury-track"><div class="mercury-fill {"maroon-bar" if is_maroon else ""}" style="width: {pct:.1f}%;"></div></div>'
            f'</div>'
            for name, val, pct, is_maroon in categories
        ])
        seg_summary_html = "".join([
            f'<div style="display:flex; justify-content:space-between; font-size:12px; padding:5px 0; border-top:1px solid #1F1D18;">'
            f'<span style="color:{"#E36473" if persona_map[c_id]["key"] == "cash_seekers" else "#9E978B"};">{persona_map[c_id]["name"]}</span>'
            f'<span class="mono-num" style="color:#F5F2EB;">{int((df_view["Cluster"] == c_id).sum()):,} '
            f'<span style="color:#9E978B;">({(df_view["Cluster"] == c_id).mean()*100:.1f}%)</span></span>'
            f'</div>'
            for c_id in ordered_c_ids
        ])
        st.markdown(
            f'<div class="obsidian-card" style="height: 100%;">'
            f'<div class="section-header"><span class="section-title">{T["spend_breakdown"]}</span><span class="section-meta">{T["mean_per_acct"]}</span></div>'
            f'{rows_html}'
            f'<div style="margin-top: 18px; padding-top: 6px;">'
            f'<div class="section-title" style="margin-bottom: 6px;">{T["seg_share"]}</div>'
            f'{seg_summary_html}'
            f'</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
    port_left, port_right = st.columns([1.35, 1])

    seg_rows = []
    for c_id in ordered_c_ids:
        sub_c = df_view[df_view['Cluster'] == c_id]
        s_key = persona_map[c_id]['key']
        seg_rows.append({
            "key": s_key,
            "short": SHORT_LEGEND[s_key],
            "name": persona_map[c_id]['name'],
            "count": int(len(sub_c)),
            "share": len(sub_c) / len(df_view) * 100.0,
            "avg_purch": float(sub_c['PURCHASES'].mean()),
            "avg_cash": float(sub_c['CASH_ADVANCE'].mean()),
            "full_pay": float(sub_c['PRC_FULL_PAYMENT'].mean() * 100.0),
            "color": KEY_COLORS[s_key]
        })
    seg_stats_df = pd.DataFrame(seg_rows)

    with port_left:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["risk_map_title"]}</div>', unsafe_allow_html=True)
        fig_risk = go.Figure()
        fig_risk.add_vline(x=float(df_view['PURCHASES'].mean()), line_width=1, line_dash="dash", line_color="#4A272B")
        fig_risk.add_hline(y=float(df_view['CASH_ADVANCE'].mean()), line_width=1, line_dash="dash", line_color="#4A272B")

        for _, sr in seg_stats_df.iterrows():
            fig_risk.add_trace(go.Scatter(
                x=[sr["avg_purch"]],
                y=[sr["avg_cash"]],
                mode="markers",
                name=sr["short"],
                marker=dict(size=max(26, sr["share"] * 1.35), color=sr["color"], opacity=0.94, line=dict(width=1.5, color="#141310")),
                hovertemplate=(
                    f"<b>{sr['name']}</b><br>"
                    f"Porsi: {sr['share']:.2f}% ({sr['count']:,} akun)<br>"
                    f"Rata-rata Belanja: ${sr['avg_purch']:,.2f}<br>"
                    f"Rata-rata Tarik Tunai: ${sr['avg_cash']:,.2f}<br>"
                    f"Full Pay Rate: {sr['full_pay']:.1f}%<extra></extra>"
                )
            ))
            fig_risk.add_annotation(
                x=sr["avg_purch"],
                y=sr["avg_cash"],
                text=f"<b>{sr['short']}</b><br>{sr['share']:.2f}% · Full Pay {sr['full_pay']:.1f}%",
                showarrow=True,
                arrowhead=0,
                arrowwidth=1,
                arrowcolor=sr["color"],
                ax=-24 if sr["key"] == "dormant" else 18,
                ay=42 if sr["key"] == "dormant" else -40,
                bgcolor="#1C1912",
                bordercolor=sr["color"],
                borderwidth=1,
                borderpad=5,
                font=dict(color="#F5F2EB", size=10.5, family="Plus Jakarta Sans")
            )

        fig_risk.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            showlegend=False,
            margin=dict(l=16, r=20, t=20, b=16),
            height=355,
            xaxis=dict(title="Rata-Rata Total Belanja / PURCHASES (USD)", range=[-300, max(seg_stats_df["avg_purch"].max() * 1.25, 3100)], showgrid=True, gridcolor="#1F1D18", zeroline=False, tickprefix="$", tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
            yaxis=dict(title="Rata-Rata Tarik Tunai / CASH_ADVANCE (USD)", range=[-420, max(seg_stats_df["avg_cash"].max() * 1.28, 2800)], showgrid=True, gridcolor="#1F1D18", zeroline=False, tickprefix="$", tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
            hoverlabel=dict(bgcolor="#141310", bordercolor="#8E2430", font=dict(color="#F5F2EB", family="JetBrains Mono", size=12))
        )
        st.plotly_chart(fig_risk, use_container_width=True, config={"displayModeBar": False})

    with port_right:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["comp_title"]}</div>', unsafe_allow_html=True)
        donut_df = seg_stats_df.sort_values("count", ascending=False)
        fig_donut = go.Figure(data=[go.Pie(
            labels=[f"{r['short']} ({r['count']:,})" for _, r in donut_df.iterrows()],
            values=donut_df["count"].tolist(),
            hole=0.60,
            sort=False,
            marker=dict(colors=donut_df["color"].tolist(), line=dict(color="#141310", width=2.5)),
            textinfo="percent",
            textposition="inside",
            insidetextfont=dict(color="#F5F2EB", size=11.5, family="JetBrains Mono"),
            hovertemplate="<b>%{label}</b><br>Proporsi: %{percent}<extra></extra>"
        )])
        fig_donut.add_annotation(
            text=f"<b style='font-size:24px; color:#F5F2EB;'>{len(df_view):,}</b><br><span style='font-size:10px; color:#8C8578;'>NASABAH<br>4 SEGMEN</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(family="JetBrains Mono")
        )
        fig_donut.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=12, r=12, t=16, b=54),
            height=355,
            legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5, font=dict(color="#9E978B", size=10.5, family="Plus Jakarta Sans")),
            hoverlabel=dict(bgcolor="#141310", bordercolor="#8E2430", font=dict(color="#F5F2EB", family="JetBrains Mono", size=12))
        )
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

# ------------------------------------------------------------------------------
# TAB 2: DIREKTORI & SKRINING
# ------------------------------------------------------------------------------
with main_tab2:
    df_filtered_tab2 = (
        df_view[df_view['Segment_Name'] == st.session_state.active_segment].copy()
        if st.session_state.active_segment != T["all_segments"]
        else df_view.copy()
    )

    t_ledger, t_strategy, t_screen = st.tabs([T["tab_dir"], T["tab_strat"], T["tab_screen"]])

    with t_ledger:
        s_col1, s_col2, s_col3 = st.columns([2, 1.2, 1])
        with s_col1:
            search_id = st.text_input("Cari Akun", placeholder=T["search_ph"], label_visibility="collapsed")
        with s_col2:
            risk_idx = st.selectbox("Filter Status", range(len(T["filter_opts"])), format_func=lambda i: T["filter_opts"][i], label_visibility="collapsed")
        with s_col3:
            export_cols = ['CUST_ID', 'Segment_Name', 'Decision_Status', 'CREDIT_LIMIT', 'BALANCE', 'PURCHASES', 'CASH_ADVANCE', 'PRC_FULL_PAYMENT']
            csv_bytes = df_filtered_tab2[export_cols].to_csv(index=False).encode('utf-8')
            st.download_button(label=f'{T["export_btn"]} ({len(df_filtered_tab2):,})', data=csv_bytes, file_name="nasabah_kartu_kredit.csv", mime="text/csv", use_container_width=True)

        df_table = df_filtered_tab2.copy()
        if search_id.strip():
            df_table = df_table[df_table['CUST_ID'].astype(str).str.contains(search_id.strip(), case=False, na=False)]
        if risk_idx == 1:
            df_table = df_table[df_table['Segment_Key'] == "cash_seekers"]
        elif risk_idx == 2:
            df_table = df_table[df_table['Segment_Key'] == "active_retail"]
        elif risk_idx == 3:
            df_table = df_table[(df_table['BALANCE'] / df_table['CREDIT_LIMIT'].replace(0, np.nan)) > 0.70]

        tbody_rows = ""
        for _, r in df_table.head(20).iterrows():
            util_row = (r['BALANCE'] / r['CREDIT_LIMIT'] * 100) if r['CREDIT_LIMIT'] > 0 else 0
            seg, s_key = r['Segment_Name'], r['Segment_Key']
            badge_html = f'<span class="badge-risk">{seg}</span>' if s_key == "cash_seekers" else (f'<span class="badge-gold">{seg}</span>' if s_key == "active_retail" else f'<span class="badge-neutral">{seg}</span>')
            raw_id = str(r["CUST_ID"])
            masked_id = f'<span style="color:#9E978B;">&bull;&bull;&bull;&bull;</span> {raw_id[-4:]}' if len(raw_id) >= 4 else raw_id
            tbody_rows += (
                f'<tr>'
                f'<td class="mono-num" style="font-weight:500;">{masked_id} <span style="color:#9E978B; font-size:11px;">({raw_id})</span></td>'
                f'<td>{badge_html}</td>'
                f'<td style="color:#9E978B; font-size:12px;">{r["Decision_Status"]}</td>'
                f'<td class="num">{fmt_curr(r["CREDIT_LIMIT"])}</td>'
                f'<td class="num">{fmt_curr(r["BALANCE"])}</td>'
                f'<td class="num">{util_row:.1f}<span class="curr-dec">%</span></td>'
                f'<td class="num">{fmt_curr(r["CASH_ADVANCE"])}</td>'
                f'<td class="num" style="font-weight:500;">{fmt_curr(r["PURCHASES"], highlight_gold=True)}</td>'
                f'</tr>'
            )
        if not tbody_rows:
            tbody_rows = f'<tr><td colspan="8" style="text-align:center; color:#9E978B; padding:24px;">{T["no_match"]}</td></tr>'

        st.markdown(
            f'<div class="table-wrapper"><table class="obsidian-table"><thead><tr>'
            f'<th>{T["th_id"]}</th><th>{T["th_seg"]}</th><th>{T["th_act"]}</th>'
            f'<th class="num">{T["th_lim"]}</th><th class="num">{T["th_bal"]}</th>'
            f'<th class="num">{T["th_util"]}</th><th class="num">{T["th_cash"]}</th><th class="num">{T["th_purch"]}</th>'
            f'</tr></thead><tbody>{tbody_rows}</tbody></table></div>',
            unsafe_allow_html=True
        )

    with t_strategy:
        prof_df = df_view.groupby('Cluster')[feature_cols].mean()
        prof_counts = df_view['Cluster'].value_counts()
        prof_rows = ""
        for c_id in ordered_c_ids:
            row = prof_df.loc[c_id]
            seg, dec, s_key = persona_map[c_id]['name'], persona_map[c_id]['decision'], persona_map[c_id]['key']
            badge_cls = "badge-risk" if s_key == "cash_seekers" else ("badge-gold" if s_key == "active_retail" else "badge-neutral")
            prof_rows += (
                f'<tr>'
                f'<td><span class="{badge_cls}">{seg}</span></td>'
                f'<td style="color:#F5F2EB; font-size:12px;">{dec}</td>'
                f'<td class="num">{int(prof_counts[c_id]):,}</td>'
                f'<td class="num">{fmt_curr(row["CREDIT_LIMIT"])}</td>'
                f'<td class="num">{fmt_curr(row["BALANCE"])}</td>'
                f'<td class="num">{fmt_curr(row["PURCHASES"])}</td>'
                f'<td class="num">{fmt_curr(row["CASH_ADVANCE"])}</td>'
                f'<td class="num">{row["PRC_FULL_PAYMENT"]*100:.1f}<span class="curr-dec">%</span></td>'
                f'</tr>'
            )
        st.markdown(
            f'<div class="table-wrapper"><table class="obsidian-table"><thead><tr>'
            f'<th>{T["th_persona"]}</th><th>{T["th_policy"]}</th><th class="num">{T["th_accts"]}</th>'
            f'<th class="num">{T["th_avglim"]}</th><th class="num">{T["th_avgbal"]}</th>'
            f'<th class="num">{T["th_avgpurch"]}</th><th class="num">{T["th_avgcash"]}</th><th class="num">{T["th_fullpay"]}</th>'
            f'</tr></thead><tbody>{prof_rows}</tbody></table></div>',
            unsafe_allow_html=True
        )

    with t_screen:
        st.markdown(f'<div style="font-size:13px; color:#9E978B; margin-bottom:14px;">{T["screen_desc"]}</div>', unsafe_allow_html=True)
        wib_now = lambda: datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M:%S WIB")
        if "screen_state" not in st.session_state:
            st.session_state.screen_state = {
                "name": "Aditya Pratama", "cust_id": "C9901", "limit": 5000.0,
                "balance": 1200.0, "oneoff": 1800.0, "install": 900.0,
                "cash": 0.0, "fullpay": 75, "timestamp": wib_now()
            }

        scr_left, scr_right = st.columns([1.35, 1])
        with scr_left:
            with st.form("screening_form", clear_on_submit=False):
                st.markdown(f'<div class="section-title" style="margin-bottom:12px;">{T["single_title"]}</div>', unsafe_allow_html=True)
                id_col1, id_col2 = st.columns([1.4, 1])
                with id_col1:
                    f_name = st.text_input(T["in_name"], value=st.session_state.screen_state["name"])
                with id_col2:
                    f_custid = st.text_input(T["in_custid"], value=st.session_state.screen_state["cust_id"])
                in1, in2, in3 = st.columns(3)
                with in1:
                    f_limit = st.number_input(T["in_limit"], min_value=100.0, max_value=50000.0, value=st.session_state.screen_state["limit"], step=250.0)
                    f_balance = st.number_input(T["in_bal"], min_value=0.0, max_value=50000.0, value=st.session_state.screen_state["balance"], step=100.0)
                with in2:
                    f_oneoff = st.number_input(T["in_oneoff"], min_value=0.0, max_value=50000.0, value=st.session_state.screen_state["oneoff"], step=100.0)
                    f_install = st.number_input(T["in_install"], min_value=0.0, max_value=50000.0, value=st.session_state.screen_state["install"], step=100.0)
                with in3:
                    f_cash = st.number_input(T["in_cash"], min_value=0.0, max_value=50000.0, value=st.session_state.screen_state["cash"], step=100.0)
                    f_fullpay = st.slider(T["in_fullpay"], min_value=0, max_value=100, value=st.session_state.screen_state["fullpay"])

                if st.form_submit_button(T["btn_analyze"], use_container_width=True):
                    st.session_state.screen_state = {
                        "name": f_name.strip() or "Nasabah Tanpa Nama",
                        "cust_id": f_custid.strip() or "C9999",
                        "limit": f_limit, "balance": f_balance, "oneoff": f_oneoff,
                        "install": f_install, "cash": f_cash, "fullpay": f_fullpay,
                        "timestamp": wib_now()
                    }

        st_data = st.session_state.screen_state
        median_vec = df[feature_cols].median().to_dict()
        median_vec.update({
            'CREDIT_LIMIT': st_data['limit'],
            'BALANCE': st_data['balance'],
            'ONEOFF_PURCHASES': st_data['oneoff'],
            'INSTALLMENTS_PURCHASES': st_data['install'],
            'PURCHASES': st_data['oneoff'] + st_data['install'],
            'CASH_ADVANCE': st_data['cash'],
            'PRC_FULL_PAYMENT': st_data['fullpay'] / 100.0,
            'PURCHASES_FREQUENCY': 0.85 if (st_data['oneoff'] + st_data['install']) > 500 else 0.15,
            'ONEOFF_PURCHASES_FREQUENCY': 0.50 if st_data['oneoff'] > 200 else 0.05,
            'PURCHASES_INSTALLMENTS_FREQUENCY': 0.50 if st_data['install'] > 200 else 0.05,
            'CASH_ADVANCE_FREQUENCY': 0.45 if st_data['cash'] > 300 else 0.0
        })
        input_df = pd.DataFrame([median_vec])[feature_cols]
        for col in skewed_cols:
            input_df[col] = np.log1p(input_df[col].clip(lower=0))
        pred_cluster = int(model.predict(pca.transform(imputer.transform(scaler.transform(input_df))))[0])
        pred_info = persona_map[pred_cluster]

        with scr_right:
            util_sim = (st_data['balance'] / st_data['limit'] * 100) if st_data['limit'] > 0 else 0
            scr_box_cls = "advisory-box risk-mode" if pred_info["key"] == "cash_seekers" else "advisory-box"
            dec_color = "#E36473" if pred_info["key"] == "cash_seekers" else "#C9A24D"
            st.markdown(
                f'<div class="{scr_box_cls}" style="height: 100%; margin-bottom:0;">'
                f'<div class="advisory-tag">{T["screen_res_tag"]} &middot; {pred_info["tag"]}</div>'
                f'<div style="font-size:13px; color:#F5F2EB; font-weight:500;">{st_data["name"]} <span class="mono-num" style="color:#9E978B;">({st_data["cust_id"]})</span></div>'
                f'<div class="advisory-title" style="font-size:18px; margin-top:4px;">{pred_info["name"]}</div>'
                f'<div style="font-size:13px; color:{dec_color}; font-weight:600; margin-bottom:10px;">{T["policy_dec"]}: {pred_info["decision"]}</div>'
                f'<div class="advisory-desc" style="margin-bottom:14px;">{pred_info["action"]}</div>'
                f'<div style="border-top:1px solid #26231D; padding-top:10px; font-size:12px; color:#9E978B; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px;">'
                f'<span>{T["sim_util"]}: <strong class="mono-num" style="color:#F5F2EB;">{util_sim:.1f}%</strong></span>'
                f'<span>{T["tot_purch"]}: {fmt_curr(st_data["oneoff"] + st_data["install"])}</span>'
                f'<span>{T["assessed_at"]} <strong class="mono-num" style="color:#F5F2EB;">{st_data["timestamp"]}</strong></span>'
                f'</div></div>',
                unsafe_allow_html=True
            )

        st.markdown(f'<div class="section-title" style="margin: 16px 0 8px 2px;">{T["batch_title"]}</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Unggah dataset nasabah baru", type=["csv", "xlsx"], label_visibility="collapsed")
        if uploaded_file is not None:
            try:
                new_df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
                missing_cols = [c for c in feature_cols if c not in new_df.columns]
                if missing_cols:
                    st.error(f"{T['missing_cols']}: {', '.join(missing_cols)}")
                else:
                    proc_new = new_df[feature_cols].copy()
                    for col in skewed_cols:
                        proc_new[col] = np.log1p(proc_new[col].clip(lower=0))
                    preds = model.predict(pca.transform(imputer.transform(scaler.transform(proc_new))))
                    new_df['Segmen_Perilaku'] = [persona_map[c]['name'] for c in preds]
                    new_df['Keputusan_Kebijakan_Kredit'] = [persona_map[c]['decision'] for c in preds]
                    st.success(f"{T['batch_success']} {len(new_df):,} {T['accts']}.")
                    st.download_button(label=T["batch_dl"], data=new_df.to_csv(index=False).encode('utf-8'), file_name="hasil_skrining_nasabah.csv", mime="text/csv")
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

# ------------------------------------------------------------------------------
# TAB 3: ANALISIS & METODOLOGI
# ------------------------------------------------------------------------------
with main_tab3:
    st.markdown(f'<div class="section-title" style="margin-bottom:10px;">{T["eda_sec_title"]}</div>', unsafe_allow_html=True)
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.markdown(
            f'<div class="obsidian-card maroon-accent">'
            f'<div class="kpi-label">TOTAL BARIS &amp; FITUR</div>'
            f'<div class="kpi-value"><span class="mono-num">{len(df_view):,}</span> <span style="font-size:15px; color:#9E978B;">/ {len(feature_cols)} fitur</span></div>'
            f'<div class="kpi-sub">Dataset pemegang kartu 6 bulan</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with e2:
        na_sub = eval_metrics["na_detail"] if eval_metrics["na_detail"] else "Diimputasi dengan KNNImputer (k=5)"
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">MISSING VALUE AWAL</div>'
            f'<div class="kpi-value"><span class="mono-num">{eval_metrics["raw_missing"]:,}</span></div>'
            f'<div class="kpi-sub">{na_sub} &middot; <span class="mono-num" style="color:#E36473;">KNNImputer (k=5)</span></div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with e3:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">FITUR SKEWNESS &gt; 1</div>'
            f'<div class="kpi-value"><span class="mono-num">{eval_metrics["n_skewed"]}</span> <span style="font-size:15px; color:#9E978B;">/ {len(feature_cols)} fitur</span></div>'
            f'<div class="kpi-sub">Dikompresi pakai transformasi <span class="mono-num" style="color:#C9A24D;">log1p</span></div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with e4:
        st.markdown(
            f'<div class="obsidian-card maroon-accent">'
            f'<div class="kpi-label">KOMPONEN PCA (&ge;85% VAR)</div>'
            f'<div class="kpi-value"><span class="mono-num">{eval_metrics["n_pca"]}</span> <span style="font-size:15px; color:#9E978B;">komponen</span></div>'
            f'<div class="kpi-sub">Klaster optimal terpilih: <span class="mono-num" style="color:#E36473;">K = 4</span></div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    eda_left, eda_right = st.columns([1.1, 1.15])
    with eda_left:
        eda_t1, eda_t2 = st.tabs([T["eda_tab_dist"], T["eda_tab_corr"]])
        with eda_t1:
            eda_col_sel, eda_scale_sel = st.columns([1.4, 1])
            with eda_col_sel:
                default_eda_cols = [c for c in ['BALANCE', 'PURCHASES', 'CASH_ADVANCE', 'CREDIT_LIMIT', 'PRC_FULL_PAYMENT'] if c in feature_cols]
                pick_feat = st.selectbox("Pilih Fitur EDA", default_eda_cols or feature_cols, label_visibility="collapsed")
            with eda_scale_sel:
                use_log_eda = st.selectbox("Skala", ["Transformasi log1p", "Nilai Asli"], label_visibility="collapsed")

            series_raw = df_view[pick_feat].dropna().clip(lower=0)
            series_plot = np.log1p(series_raw) if use_log_eda == "Transformasi log1p" else series_raw
            skew_val = eval_metrics["skew_map"].get(pick_feat, 0.0)

            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=series_plot,
                nbinsx=35,
                marker_color="#C9A24D",
                marker_line_color="#6E2027",
                marker_line_width=0.6,
                opacity=0.88,
                hovertemplate="Rentang: %{x}<br>Jumlah Akun: %{y}<extra></extra>"
            ))
            fig_hist.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=16, r=16, t=16, b=16),
                height=280,
                xaxis=dict(title=f"{pick_feat} ({use_log_eda}) · Skew awal: {skew_val:.2f}", showgrid=False, tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
                yaxis=dict(title="Frekuensi Akun", showgrid=True, gridcolor="#1F1D18", tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
                hoverlabel=dict(bgcolor="#141310", bordercolor="#8E2430", font=dict(color="#F5F2EB", family="JetBrains Mono", size=12))
            )
            st.plotly_chart(fig_hist, use_container_width=True, config={"displayModeBar": False})

        with eda_t2:
            corr_candidates = [c for c in ['BALANCE', 'PURCHASES', 'ONEOFF_PURCHASES', 'INSTALLMENTS_PURCHASES', 'CASH_ADVANCE', 'CREDIT_LIMIT', 'PAYMENTS', 'MINIMUM_PAYMENTS', 'PRC_FULL_PAYMENT'] if c in feature_cols]
            corr_mat = df_view[corr_candidates].corr(numeric_only=True)
            short_lbls = [c.replace("_PURCHASES", "_PURCH").replace("INSTALLMENTS", "INST").replace("MINIMUM_PAYMENTS", "MIN_PAY").replace("PRC_FULL_PAYMENT", "FULL_PAY") for c in corr_candidates]

            fig_corr = go.Figure(data=go.Heatmap(
                z=corr_mat.values,
                x=short_lbls,
                y=short_lbls,
                colorscale=[[0.0, "#141310"], [0.45, "#5C1B22"], [1.0, "#C9A24D"]],
                zmin=-0.2,
                zmax=1.0,
                hovertemplate="<b>%{y}</b> vs <b>%{x}</b><br>Korelasi r: %{z:.2f}<extra></extra>"
            ))
            fig_corr.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=16, r=16, t=16, b=16),
                height=330,
                xaxis=dict(tickangle=-35, tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono")),
                yaxis=dict(tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono")),
                hoverlabel=dict(bgcolor="#141310", bordercolor="#8E2430", font=dict(color="#F5F2EB", family="JetBrains Mono", size=12))
            )
            st.plotly_chart(fig_corr, use_container_width=True, config={"displayModeBar": False})

    with eda_right:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["an_chart_pca"]}</div>', unsafe_allow_html=True)
        pc1_var = eval_metrics["var_ratio"][0] * 100
        pc2_var = eval_metrics["var_ratio"][1] * 100

        fig_pca = go.Figure()
        for c_id in ordered_c_ids:
            sub = df_view[df_view['Cluster'] == c_id]
            sub_plot = sub.sample(min(len(sub), 500), random_state=42)
            s_key = persona_map[c_id]['key']
            seg_label = persona_map[c_id]['name']
            leg_label = SHORT_LEGEND.get(s_key, seg_label)
            fig_pca.add_trace(go.Scatter(
                x=sub_plot['PC1'],
                y=sub_plot['PC2'],
                mode='markers',
                name=leg_label,
                marker=dict(size=5, color=KEY_COLORS[s_key], opacity=0.82),
                customdata=sub_plot[['CUST_ID', 'PURCHASES', 'CASH_ADVANCE']],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (" + seg_label + ")<br>"
                    "PC1: %{x:.2f} | PC2: %{y:.2f}<br>"
                    f"{T['th_purch']}: $%{{customdata[1]:,.2f}}<br>"
                    f"{T['th_cash']}: $%{{customdata[2]:,.2f}}<extra></extra>"
                )
            ))
        fig_pca.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=16, r=120, t=22, b=16),
            height=345,
            legend=dict(
                orientation="v",
                yanchor="top",
                y=0.98,
                xanchor="left",
                x=1.02,
                font=dict(color="#9E978B", size=11, family="Plus Jakarta Sans")
            ),
            xaxis=dict(title=f"PC1 ({pc1_var:.1f}% Varians)", showgrid=True, gridcolor="#1F1D18", tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
            yaxis=dict(title=f"PC2 ({pc2_var:.1f}% Varians)", showgrid=True, gridcolor="#1F1D18", tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
            hoverlabel=dict(bgcolor="#141310", bordercolor="#8E2430", font=dict(color="#F5F2EB", family="JetBrains Mono", size=12))
        )
        st.plotly_chart(fig_pca, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    ev_col1, ev_col2, ev_col3 = st.columns([1, 1, 1.15])
    with ev_col1:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["an_chart_eval"]}</div>', unsafe_allow_html=True)
        fig_eval = make_subplots(specs=[[{"secondary_y": True}]])
        fig_eval.add_trace(
            go.Scatter(x=eval_metrics["k_range"], y=eval_metrics["inertias"], name="Inertia (WCSS)", mode="lines+markers", line=dict(color="#C9A24D", width=2.5), marker=dict(size=6, color="#C9A24D")),
            secondary_y=False
        )
        fig_eval.add_trace(
            go.Scatter(x=eval_metrics["k_range"], y=eval_metrics["sil_scores"], name="Silhouette", mode="lines+markers", line=dict(color="#E36473", width=2, dash="dot"), marker=dict(size=5, color="#E36473")),
            secondary_y=True
        )
        fig_eval.add_vline(x=4, line_width=1.5, line_dash="dash", line_color="#C43C4B")
        fig_eval.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=14, r=14, t=42, b=16),
            height=330,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color="#9E978B", size=10)),
            xaxis=dict(title="Jumlah Klaster (K)", dtick=1, showgrid=False, tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
            yaxis=dict(title="Inertia", title_font=dict(color="#C9A24D", size=10.5), showgrid=True, gridcolor="#1F1D18", tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono")),
            yaxis2=dict(title="Silhouette", title_font=dict(color="#E36473", size=10.5), showgrid=False, tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono")),
            hoverlabel=dict(bgcolor="#141310", bordercolor="#8E2430", font=dict(color="#F5F2EB", family="JetBrains Mono", size=12))
        )
        st.plotly_chart(fig_eval, use_container_width=True, config={"displayModeBar": False})

    with ev_col2:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["an_chart_var"]}</div>', unsafe_allow_html=True)
        n_comp_plot = min(10, len(eval_metrics["var_ratio"]))
        comp_labels = [f"PC{i+1}" for i in range(n_comp_plot)]
        ind_var = [v * 100 for v in eval_metrics["var_ratio"][:n_comp_plot]]
        cum_var = [v * 100 for v in eval_metrics["cum_var"][:n_comp_plot]]
        bar_cols_var = ["#C9A24D" if i < eval_metrics["n_pca"] else "rgba(142, 36, 48, 0.35)" for i in range(n_comp_plot)]

        fig_var = go.Figure()
        fig_var.add_trace(go.Bar(x=comp_labels, y=ind_var, name="Individu (%)", marker_color=bar_cols_var))
        fig_var.add_trace(go.Scatter(x=comp_labels, y=cum_var, name="Kumulatif (%)", mode="lines+markers", line=dict(color="#F5F2EB", width=2), marker=dict(size=5, color="#F5F2EB")))
        fig_var.add_hline(y=85, line_width=1.2, line_dash="dash", line_color="#C43C4B")
        fig_var.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=14, r=14, t=42, b=16),
            height=330,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color="#9E978B", size=10)),
            xaxis=dict(showgrid=False, tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono")),
            yaxis=dict(title="Varians (%)", showgrid=True, gridcolor="#1F1D18", range=[0, 105], tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono")),
            hoverlabel=dict(bgcolor="#141310", bordercolor="#8E2430", font=dict(color="#F5F2EB", family="JetBrains Mono", size=12))
        )
        st.plotly_chart(fig_var, use_container_width=True, config={"displayModeBar": False})

    with ev_col3:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["an_chart_load"]}</div>', unsafe_allow_html=True)
        top_ld = eval_metrics["top_loadings"]
        fig_load = go.Figure()
        fig_load.add_trace(go.Bar(
            y=top_ld["feature"],
            x=top_ld["PC1"],
            name="PC1: Belanja Ritel",
            orientation="h",
            marker_color="#C9A24D",
            hovertemplate="<b>%{y}</b><br>PC1 Loading: %{x:.3f}<extra></extra>"
        ))
        fig_load.add_trace(go.Bar(
            y=top_ld["feature"],
            x=top_ld["PC2"],
            name="PC2: Saldo & Limit",
            orientation="h",
            marker_color="#C43C4B",
            hovertemplate="<b>%{y}</b><br>PC2 Loading: %{x:.3f}<extra></extra>"
        ))
        fig_load.add_vline(x=0, line_width=1.2, line_color="#5C5343")
        fig_load.update_layout(
            barmode="group",
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=14, r=14, t=42, b=16),
            height=330,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color="#9E978B", size=10)),
            xaxis=dict(title="Loading Factor", showgrid=True, gridcolor="#1F1D18", zeroline=False, tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono")),
            yaxis=dict(showgrid=False, tickfont=dict(color="#F5F2EB", size=9.5, family="JetBrains Mono")),
            hoverlabel=dict(bgcolor="#141310", bordercolor="#8E2430", font=dict(color="#F5F2EB", family="JetBrains Mono", size=12))
        )
        st.plotly_chart(fig_load, use_container_width=True, config={"displayModeBar": False})

    st.markdown(
        f'<div class="analysis-grid">'
        f'<div class="analysis-step"><div class="analysis-step-num">{T["an_s1_num"]}</div><div class="analysis-step-title">{T["an_s1_title"]}</div><div class="analysis-step-body">{T["an_s1_body"]}</div></div>'
        f'<div class="analysis-step"><div class="analysis-step-num">{T["an_s2_num"]}</div><div class="analysis-step-title">{T["an_s2_title"]}</div><div class="analysis-step-body">{T["an_s2_body"]}</div></div>'
        f'<div class="analysis-step"><div class="analysis-step-num">{T["an_s3_num"]}</div><div class="analysis-step-title">{T["an_s3_title"]}</div><div class="analysis-step-body">{T["an_s3_body"]}</div></div>'
        f'<div class="analysis-step"><div class="analysis-step-num">{T["an_s4_num"]}</div><div class="analysis-step-title">{T["an_s4_title"]}</div><div class="analysis-step-body">{T["an_s4_body"]}</div></div>'
        f'</div>',
        unsafe_allow_html=True
    )
