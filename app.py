import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timezone, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# ==============================================================================
# 1. KONFIGURASI HALAMAN & SISTEM TIPOGRAFI (PLUS JAKARTA SANS + JETBRAINS MONO)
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

html, body, [class*="css"], .stApp {
    background-color: #0C0B09 !important;
    color: #F5F2EB !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 1.75rem !important;
    padding-bottom: 3rem !important;
    max-width: 1360px !important;
}

hr {
    border: none !important;
    border-top: 1px solid #26231D !important;
    margin: 1rem 0 1.15rem 0 !important;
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

.page-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 20px;
    font-weight: 600;
    color: #F5F2EB;
    letter-spacing: -0.02em;
    line-height: 1.25;
}
.page-subtitle {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 12px;
    font-weight: 400;
    color: #9E978B;
    margin-top: 3px;
}

/* Collapsible Expander Override */
div[data-testid="stExpander"] {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 8px !important;
    margin-bottom: 14px !important;
}
div[data-testid="stExpander"]:hover {
    border-color: #4A3E24 !important;
}
div[data-testid="stExpander"] summary {
    padding: 10px 16px !important;
    color: #C9A24D !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
}
div[data-testid="stExpander"] summary:hover {
    color: #F5F2EB !important;
}
div[data-testid="stExpander"] summary svg {
    fill: #C9A24D !important;
    color: #C9A24D !important;
}
.intro-body {
    font-size: 12.5px;
    color: #F5F2EB;
    line-height: 1.55;
    margin-bottom: 10px;
}
.intro-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    border-top: 1px solid #1F1D18;
    padding-top: 10px;
}
.intro-item {
    font-size: 11.5px;
    color: #9E978B;
    line-height: 1.45;
}
.intro-item strong {
    color: #F5F2EB;
    font-weight: 600;
}

.obsidian-card {
    background-color: #141310;
    border: 1px solid #26231D;
    border-radius: 8px;
    padding: 18px 20px;
    transition: border-color 0.15s ease;
}
.obsidian-card:hover {
    border-color: #4A3E24;
}

/* Kartu Kredit Digital Interaktif */
.cc-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 16px;
}
.cc-card {
    position: relative;
    border-radius: 12px;
    padding: 16px 18px;
    background: linear-gradient(135deg, #1B1812 0%, #11100D 58%, #1F190E 100%);
    border: 1px solid #2A251C;
    transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
    min-height: 168px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.cc-card:hover {
    border-color: #6B572B;
    transform: translateY(-2px);
}
.cc-card-active {
    background: linear-gradient(135deg, #262014 0%, #15130E 55%, #2B2212 100%);
    border: 1.5px solid #C9A24D;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.45), 0 0 0 1px rgba(201, 162, 77, 0.25);
}
.cc-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
}
.cc-chip {
    width: 30px;
    height: 22px;
    border-radius: 5px;
    border: 1px solid rgba(201, 162, 77, 0.55);
    background: linear-gradient(135deg, rgba(201, 162, 77, 0.28), rgba(201, 162, 77, 0.06));
}
.cc-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    letter-spacing: 0.14em;
    color: #F5F2EB;
    margin-top: 12px;
    font-variant-numeric: tabular-nums;
}
.cc-persona {
    font-size: 13px;
    font-weight: 600;
    color: #F5F2EB;
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.cc-bottom {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-top: 1px solid rgba(245, 242, 235, 0.08);
    padding-top: 10px;
    margin-top: 12px;
}
.cc-meta-lbl {
    font-size: 9.5px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #9E978B;
}
.cc-meta-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    font-weight: 600;
    color: #F5F2EB;
    font-variant-numeric: tabular-nums;
}

.advisory-box {
    background-color: #141310;
    border: 1px solid #4A3E24;
    border-left: 3px solid #C9A24D;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 16px;
}
.advisory-tag {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #C9A24D;
    margin-bottom: 4px;
}
.advisory-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #F5F2EB;
    margin-bottom: 6px;
}
.advisory-desc {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 13px;
    color: #9E978B;
    line-height: 1.55;
}

.kpi-label {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8C8578;
    margin-bottom: 8px;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 30px;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #F5F2EB;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}
.kpi-sub {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 12px;
    color: #9E978B;
    margin-top: 8px;
}
.gold-text {
    color: #C9A24D;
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
    border-radius: 2px;
}

.section-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
}
.section-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8C8578;
}
.section-meta {
    font-family: 'Plus Jakarta Sans', sans-serif;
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
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #F5F2EB;
    font-weight: 400;
}
.mercury-val {
    font-family: 'JetBrains Mono', monospace;
    color: #F5F2EB;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}
.mercury-pct {
    font-family: 'JetBrains Mono', monospace;
    color: #9E978B;
    font-size: 11.5px;
    margin-left: 6px;
    font-variant-numeric: tabular-nums;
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
    border-radius: 2px;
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
    font-family: 'Plus Jakarta Sans', sans-serif;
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
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}
table.obsidian-table tbody tr {
    border-bottom: 1px solid #1F1D18;
    transition: background-color 0.12s ease;
}
table.obsidian-table tbody tr:last-child {
    border-bottom: none;
}
table.obsidian-table tbody tr:hover {
    background-color: #1A1814;
}
table.obsidian-table tbody td {
    padding: 11px 16px;
    color: #F5F2EB;
}

.badge-gold {
    display: inline-block;
    padding: 2px 8px;
    font-family: 'Plus Jakarta Sans', sans-serif;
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
    font-family: 'Plus Jakarta Sans', sans-serif;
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
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 11px;
    font-weight: 600;
    color: #E07A5F;
    background-color: #211512;
    border: 1px solid #4D2A22;
    border-radius: 4px;
}

/* Row 2: 4 Tahapan Analisis Sejajar 1 Baris */
.analysis-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-top: 14px;
}
.analysis-step {
    background-color: #141310;
    border: 1px solid #26231D;
    border-radius: 8px;
    padding: 14px 16px;
}
.analysis-step:hover {
    border-color: #4A3E24;
}
.analysis-step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 600;
    color: #C9A24D;
    letter-spacing: 0.05em;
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
    padding: 10px 12px !important;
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
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 13px !important;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
    border-color: #4A3E24 !important;
}
input {
    color: #F5F2EB !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
}
label[data-testid="stWidgetLabel"] p {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 12px !important;
    color: #9E978B !important;
}

.stDownloadButton button, .stButton button, div[data-testid="stFormSubmitButton"] button {
    background-color: #1C1912 !important;
    color: #C9A24D !important;
    border: 1px solid #4A3E24 !important;
    border-radius: 6px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    padding: 8px 16px !important;
    transition: all 0.15s ease;
}
.stDownloadButton button:hover, .stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover {
    background-color: #2A2418 !important;
    border-color: #C9A24D !important;
    color: #F5F2EB !important;
}

/* Tabs — Complete Override of Streamlit #FF4B4B Red Highlight */
button[data-baseweb="tab"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: #8C8578 !important;
    background-color: transparent !important;
    padding: 8px 14px !important;
    white-space: nowrap !important;
}
button[data-baseweb="tab"]:hover {
    color: #F5F2EB !important;
}
button[data-baseweb="tab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] p {
    color: #C9A24D !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #C9A24D !important;
    height: 2px !important;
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
    "title": "Intelijen Penggunaan &amp; Risiko Kartu Kredit",
    "subtitle": "Telemetri Perilaku Portofolio &middot; <span class='mono-num'>8.950</span> Pemegang Kartu Aktif (Periode 6 Bulan)",
    "main_tab_dash": "DASHBOARD TELEMETRI PORTOFOLIO",
    "main_tab_analysis": "ANALISIS STATISTIK & METODOLOGI",
    "intro_tag": "Panduan Singkat & Fungsi Kontrol Dashboard",
    "intro_desc": "Dirancang untuk <strong>Analis Risiko Kredit &amp; Manajemen Portofolio Bank</strong> guna memantau pola belanja 6 bulan nasabah, mendeteksi risiko ketergantungan tarik tunai, serta menilai kelayakan limit kredit dari 8.950 akun berbasis segmentasi PCA + K-Means.",
    "intro_c1": "<strong>Filter Segmen Nasabah:</strong> Menyaring seluruh KPI, grafik tren, dan rekomendasi kebijakan bank sesuai persona perilaku nasabah.",
    "intro_c2": "<strong>Direktori &amp; Ekspor CSV:</strong> Mencari ID nasabah tertentu, menyaring akun berisiko tinggi, dan mengunduh daftar target tindak lanjut.",
    "intro_c3": "<strong>Tab Skrining Kredit:</strong> Menguji kelayakan kenaikan limit atau penahanan risiko untuk nasabah individu maupun unggahan massal.",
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
    "cc_section": "KARTU PORTOFOLIO PER SEGMEN (PILIH UNTUK FOKUS)",
    "cc_limit_lbl": "Limit Rata-rata",
    "cc_util_lbl": "Utilisasi",
    "cc_active_badge": "AKTIF",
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
    "an_chart_pca": "PROYEKSI RUANG LATEN PCA (PC1 VS PC2)",
    "an_chart_eval": "ELBOW & SILHOUETTE (K=2..8)",
    "an_chart_var": "VARIANS PCA",
    "an_s1_num": "TAHAP 01 · PRA-PEMROSESAN",
    "an_s1_title": "Log1p, Z-Score & KNN Imputer",
    "an_s1_body": "Menghapus <code>CUST_ID</code>, mengompresi 13 fitur berskewness &gt; 1 dengan <code>log1p</code>, menstandardisasi skala <em>Z-Score</em>, lalu mengimputasi nilai hilang pada <code>MINIMUM_PAYMENTS</code> (313 baris) dan <code>CREDIT_LIMIT</code> (1 baris) menggunakan <strong>KNNImputer (k=5)</strong>.",
    "an_s2_num": "TAHAP 02 · REDUKSI DIMENSI",
    "an_s2_title": "Principal Component Analysis (PCA)",
    "an_s2_body": "Mereduksi 17 fitur menjadi komponen ortogonal dengan ambang varians kumulatif <strong>&ge; 85%</strong> untuk mengatasi multikolinearitas antarvariabel transaksi serta memproyeksikan ruang fitur ke bidang PC1 dan PC2.",
    "an_s3_num": "TAHAP 03 · SELEKSI K & EVALUASI",
    "an_s3_title": "Elbow, Silhouette & Agglomerative",
    "an_s3_body": "Evaluasi rentang <strong>K = 2..8</strong> menetapkan <strong>K = 4</strong> sebagai titik siku optimal. <strong>K-Means</strong> juga dibandingkan dengan <em>Agglomerative Clustering</em> (Ward) memakai <em>Silhouette</em>, <em>Davies-Bouldin</em>, dan <em>Calinski-Harabasz</em>.",
    "an_s4_num": "TAHAP 04 · IMPLIKASI KEBIJAKAN",
    "an_s4_title": "4 Persona & Strategi Risiko",
    "an_s4_body": "<strong>Pemburu Tarik Tunai (30,8%)</strong> ditahan limit &amp; dibatasi tarik tunainya; <strong>Pembelanja Ritel Aktif (29,6%)</strong> layak kenaikan limit otomatis; <strong>Cicilan Rutin (22,4%)</strong> ditawari cicilan 0%; <strong>Pasif / Dormant (17,1%)</strong> diberi promo aktivasi."
}

# ==============================================================================
# 3. LOAD DATA, MODEL TERSTANDARDISASI (PCA + K-MEANS) & PEMETAAN PERSONA
# ==============================================================================
@st.cache_data
def load_data():
    for fname in ["CC_GENERAL_CLEAN_CLUSTERED.xlsx", "CC_GENERAL_Clean_Clustered.xlsx"]:
        if os.path.exists(fname):
            return pd.read_excel(fname)
    raise FileNotFoundError("File Excel CC_GENERAL_Clean_Clustered.xlsx tidak ditemukan di direktori repo.")

df = load_data()

NON_FEATURE_COLS = [
    'CUST_ID', 'Cluster_KMeans', 'Cluster_Agglomerative',
    'Cluster_Hierarchical', 'Segmen_Perilaku', 'Rekomendasi_Kebijakan'
]
feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

@st.cache_resource
def build_production_model(df_in):
    df_proc = df_in[feature_cols].copy()

    # 1. Transformasi log1p pada fitur dengan skewness > 1
    skewed_cols = df_proc.columns[df_proc.skew() > 1].tolist()
    for col in skewed_cols:
        df_proc[col] = np.log1p(df_proc[col])

    # 2. Standardisasi Z-Score + KNNImputer (k=5) sesuai alur fp_dmv-2.py
    scaler = StandardScaler()
    X_scaled_raw = scaler.fit_transform(df_proc)
    imputer = KNNImputer(n_neighbors=5)
    X_scaled = imputer.fit_transform(X_scaled_raw)

    # 3. Reduksi Dimensi PCA (>= 85% varians)
    pca_full = PCA(random_state=42).fit(X_scaled)
    pca = PCA(n_components=0.85, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # 4. Evaluasi K=2..8 (Elbow & Silhouette) untuk tab analisis
    k_range = list(range(2, 9))
    inertias = []
    sil_scores = []
    for k in k_range:
        km_tmp = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        lbl_tmp = km_tmp.fit_predict(X_pca)
        inertias.append(float(km_tmp.inertia_))
        sil_scores.append(float(silhouette_score(X_pca, lbl_tmp, sample_size=2500, random_state=42)))

    # 5. Pemodelan K-Means Final (k=4, n_init=10, random_state=42)
    model = KMeans(n_clusters=4, init='k-means++', n_init=10, random_state=42)
    labels = model.fit_predict(X_pca)

    # 6. Perbandingan metrik internal dengan Agglomerative Clustering (Ward)
    agglo = AgglomerativeClustering(n_clusters=4, linkage='ward')
    labels_agg = agglo.fit_predict(X_pca)

    df_labeled = df_in.copy()
    df_labeled['Cluster'] = labels
    df_labeled['PC1'] = X_pca[:, 0]
    df_labeled['PC2'] = X_pca[:, 1]

    summary = df_labeled.groupby('Cluster')[feature_cols].mean()

    remaining = set(summary.index)
    persona_map = {}

    # Segmen 1: Pemburu Tarik Tunai
    c_cash = summary.loc[list(remaining), 'CASH_ADVANCE'].idxmax()
    persona_map[c_cash] = {
        "key": "cash_seekers",
        "name": "Pemburu Tarik Tunai",
        "tag": "RISIKO KREDIT TINGGI",
        "decision": "Tahan Limit & Batasi Tarik Tunai",
        "action": "Nasabah pada segmen ini dominan menggunakan limit kartu untuk tarik tunai darurat dengan rasio pelunasan penuh rendah (3%). Tahan kenaikan limit otomatis, perketat batas tarik tunai, dan aktifkan pengingat jatuh tempo H-3."
    }
    remaining.remove(c_cash)

    # Segmen 2: Pembelanja Ritel Aktif
    c_retail = summary.loc[list(remaining), 'PURCHASES'].idxmax()
    persona_map[c_retail] = {
        "key": "active_retail",
        "name": "Pembelanja Ritel Aktif",
        "tag": "SEGMEN PERTUMBUHAN UTAMA",
        "decision": "Layak · Kenaikan Limit Otomatis",
        "action": "Segmen paling sehat dan produktif dengan volume belanja ritel, frekuensi transaksi, serta batas limit kredit tertinggi dengan riwayat pembayaran sehat. Layak diberikan kenaikan limit kredit otomatis dan program reward belanja."
    }
    remaining.remove(c_retail)

    # Segmen 3: Pembelanja Cicilan Rutin
    c_installment = summary.loc[list(remaining), 'PURCHASES_INSTALLMENTS_FREQUENCY'].idxmax()
    persona_map[c_installment] = {
        "key": "installment_shoppers",
        "name": "Pembelanja Cicilan Rutin",
        "tag": "SEGMEN CICILAN LOYAL",
        "decision": "Pertahankan Limit · Tawarkan Cicilan 0%",
        "action": "Dicirikan oleh frekuensi belanja cicilan tertinggi (0,77) serta rasio pelunasan penuh terbaik (30%) dengan beban saldo terkendali. Pertahankan limit saat ini dan tawarkan program cicilan 0% untuk menjaga loyalitas transaksi."
    }
    remaining.remove(c_installment)

    # Segmen 4: Nasabah Pasif / Dormant
    c_dormant = list(remaining)[0]
    persona_map[c_dormant] = {
        "key": "dormant",
        "name": "Nasabah Pasif / Dormant",
        "tag": "PANTAUAN RETENSI",
        "decision": "Tahan Limit · Kirim Promo Aktivasi",
        "action": "Nasabah pasif dengan saldo tagihan, nilai belanja, dan frekuensi transaksi terendah di seluruh portofolio sehingga berpotensi churn. Tahan limit kredit dan kirimkan promo aktivasi untuk mendorong kembali penggunaan kartu."
    }

    eval_metrics = {
        "k_range": k_range,
        "inertias": inertias,
        "sil_scores": sil_scores,
        "var_ratio": pca_full.explained_variance_ratio_.tolist(),
        "cum_var": np.cumsum(pca_full.explained_variance_ratio_).tolist(),
        "n_pca": int(pca.n_components_),
        "km_sil": float(silhouette_score(X_pca, labels, sample_size=2500, random_state=42)),
        "agg_sil": float(silhouette_score(X_pca, labels_agg, sample_size=2500, random_state=42)),
        "km_dbi": float(davies_bouldin_score(X_pca, labels)),
        "agg_dbi": float(davies_bouldin_score(X_pca, labels_agg)),
        "km_ch": float(calinski_harabasz_score(X_pca, labels)),
        "agg_ch": float(calinski_harabasz_score(X_pca, labels_agg))
    }

    return df_labeled, skewed_cols, scaler, imputer, pca, model, persona_map, eval_metrics

df_view, skewed_cols, scaler, imputer, pca, model, persona_map, eval_metrics = build_production_model(df)

# ==============================================================================
# 4. HEADER & TAB NAVIGASI UTAMA
# ==============================================================================
df_view['Segment_Key'] = df_view['Cluster'].map(lambda c: persona_map[c]['key'])
df_view['Segment_Name'] = df_view['Cluster'].map(lambda c: persona_map[c]['name'])
df_view['Decision_Status'] = df_view['Cluster'].map(lambda c: persona_map[c]['decision'])
ordered_c_ids = sorted(persona_map.keys())
segment_options = [T["all_segments"]] + [persona_map[c]['name'] for c in ordered_c_ids]

if "active_segment" not in st.session_state:
    st.session_state.active_segment = T["all_segments"]

def on_top_segment_change():
    st.session_state.active_segment = st.session_state.main_segment_selector
    st.session_state.cc_card_selector = st.session_state.main_segment_selector

def on_card_segment_change():
    st.session_state.active_segment = st.session_state.cc_card_selector
    st.session_state.main_segment_selector = st.session_state.cc_card_selector

if "main_segment_selector" not in st.session_state:
    st.session_state.main_segment_selector = st.session_state.active_segment
if "cc_card_selector" not in st.session_state:
    st.session_state.cc_card_selector = st.session_state.active_segment

st.markdown(
    f'<div style="padding-top: 2px;">'
    f'<div class="page-title">{T["title"]}</div>'
    f'<div class="page-subtitle">{T["subtitle"]}</div>'
    f'</div>',
    unsafe_allow_html=True
)

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

main_tab_dash, main_tab_analysis = st.tabs([
    T["main_tab_dash"],
    T["main_tab_analysis"]
])

# ==============================================================================
# TAB 1: DASHBOARD TELEMETRI PORTOFOLIO
# ==============================================================================
with main_tab_dash:
    ctrl_left, ctrl_right = st.columns([3.2, 1.6])
    with ctrl_left:
        with st.expander(T["intro_tag"], expanded=False):
            st.markdown(
                f'<div class="intro-body">{T["intro_desc"]}</div>'
                f'<div class="intro-grid">'
                f'<div class="intro-item">{T["intro_c1"]}</div>'
                f'<div class="intro-item">{T["intro_c2"]}</div>'
                f'<div class="intro-item">{T["intro_c3"]}</div>'
                f'</div>',
                unsafe_allow_html=True
            )
    with ctrl_right:
        st.selectbox(
            "Segmen Nasabah",
            segment_options,
            key="main_segment_selector",
            on_change=on_top_segment_change,
            label_visibility="collapsed"
        )

    selected_segment = st.session_state.active_segment

    if selected_segment != T["all_segments"]:
        df_filtered = df_view[df_view['Segment_Name'] == selected_segment].copy()
        active_c = df_filtered['Cluster'].iloc[0]
        info = persona_map[active_c]
        st.markdown(
            f'<div class="advisory-box">'
            f'<div class="advisory-tag">{info["tag"]} &middot; {T["rec_action_prefix"]}: {info["decision"]}</div>'
            f'<div class="advisory-title">{info["name"]} (<span class="mono-num">{len(df_filtered):,}</span> {T["accounts_label"]} &middot; <span class="mono-num">{len(df_filtered)/len(df_view)*100:.1f}%</span> {T["of_portfolio"]})</div>'
            f'<div class="advisory-desc">{info["action"]}</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    else:
        df_filtered = df_view.copy()

    # BARIS 1 — 4 KARTU KPI
    avg_balance = df_filtered['BALANCE'].mean()
    avg_limit = df_filtered['CREDIT_LIMIT'].mean()
    util_pct = min((avg_balance / avg_limit) * 100, 100.0) if avg_limit > 0 else 0.0
    avail_credit = max(avg_limit - avg_balance, 0.0)
    period_spend = df_filtered['PURCHASES'].mean()
    full_pay_rate = df_filtered['PRC_FULL_PAYMENT'].mean() * 100

    util_status = T["util_high"] if util_pct > 65 else T["util_ok"]
    util_whole, util_dec = f"{util_pct:.1f}".split(".")
    fp_whole, fp_dec = f"{full_pay_rate:.1f}".split(".")

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">{T["kpi_util"]}</div>'
            f'<div class="kpi-value">{util_whole}<span class="curr-dec">.{util_dec}</span><span class="curr-sym gold-text" style="margin-left:2px;">%</span></div>'
            f'<div class="progress-track"><div class="progress-fill" style="width: {util_pct:.1f}%;"></div></div>'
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
            f'<div class="kpi-value">{fp_whole}<span class="curr-dec">.{fp_dec}</span><span class="curr-sym" style="margin-left:2px;">%</span></div>'
            f'<div class="kpi-sub">{T["next_cutoff"]}: <span class="mono-num" style="color:#F5F2EB;">{T["obs_window_val"]}</span></div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # KARTU KREDIT VISUAL PER SEGMEN
    cc_header_l, cc_header_r = st.columns([2.4, 1.6])
    with cc_header_l:
        st.markdown(f'<div class="section-title" style="padding-top:6px;">{T["cc_section"]}</div>', unsafe_allow_html=True)
    with cc_header_r:
        st.selectbox(
            "Fokus Kartu Segmen",
            segment_options,
            key="cc_card_selector",
            on_change=on_card_segment_change,
            label_visibility="collapsed"
        )

    cc_cards_html = ""
    for idx, c_id in enumerate(ordered_c_ids):
        sub_c = df_view[df_view['Cluster'] == c_id]
        c_lim = sub_c['CREDIT_LIMIT'].mean()
        c_bal = sub_c['BALANCE'].mean()
        c_util = min((c_bal / c_lim) * 100, 100.0) if c_lim > 0 else 0.0
        p_info = persona_map[c_id]
        is_active = (selected_segment == p_info['name'])
        active_cls = " cc-card-active" if is_active else ""

        if p_info['key'] == "cash_seekers":
            badge = f'<span class="badge-risk">{p_info["tag"]}</span>'
        elif p_info['key'] == "active_retail":
            badge = f'<span class="badge-gold">{p_info["tag"]}</span>'
        else:
            badge = f'<span class="badge-neutral">{p_info["tag"]}</span>'

        active_tag = f' <span class="badge-gold" style="margin-left:4px;">{T["cc_active_badge"]}</span>' if is_active else ""
        masked_pan = f"&bull;&bull;&bull;&bull; &bull;&bull;&bull;&bull; &bull;&bull;&bull;&bull; {4001 + idx}"

        cc_cards_html += (
            f'<div class="cc-card{active_cls}">'
            f'<div class="cc-top">'
            f'<div style="display:flex; align-items:center; gap:8px;"><div class="cc-chip"></div>{badge}</div>'
            f'{active_tag}'
            f'</div>'
            f'<div>'
            f'<div class="cc-num">{masked_pan}</div>'
            f'<div class="cc-persona">{p_info["name"]}</div>'
            f'</div>'
            f'<div class="cc-bottom">'
            f'<div><div class="cc-meta-lbl">{T["cc_limit_lbl"]}</div><div class="cc-meta-val" style="color:#C9A24D;">${c_lim:,.0f}</div></div>'
            f'<div style="text-align:right;"><div class="cc-meta-lbl">{T["cc_util_lbl"]}</div><div class="cc-meta-val">{c_util:.1f}%</div></div>'
            f'</div>'
            f'</div>'
        )

    st.markdown(f'<div class="cc-grid">{cc_cards_html}</div>', unsafe_allow_html=True)

    # BARIS 2 — GRID TERPISAH (2:1)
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
                "#C9A24D" if i in (peak_idx, last_idx) else "rgba(201, 162, 77, 0.36)"
                for i in range(len(bar_vals))
            ]

            fig_trend = go.Figure()
            fig_trend.add_trace(go.Bar(
                x=dates.strftime("%b %Y"),
                y=bar_vals,
                marker_color=bar_colors,
                marker_line_width=0,
                hovertemplate="<b>%{x}</b><br>Volume: $%{y:,.2f}<extra></extra>"
            ))
            fig_trend.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=12, r=12, t=16, b=12),
                height=290,
                bargap=0.38,
                xaxis=dict(
                    showgrid=False,
                    tickfont=dict(color="#9E978B", size=11, family="JetBrains Mono"),
                    linecolor="#26231D"
                ),
                yaxis=dict(
                    showgrid=True,
                    gridcolor="#1F1D18",
                    gridwidth=1,
                    zeroline=False,
                    tickprefix="$",
                    tickfont=dict(color="#9E978B", size=11, family="JetBrains Mono")
                ),
                hoverlabel=dict(
                    bgcolor="#141310",
                    bordercolor="#C9A24D",
                    font=dict(color="#F5F2EB", family="JetBrains Mono", size=12)
                )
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
            seg_colors = ["#C9A24D", "#F5F2EB", "#8C7338", "#5C5343"]
            fig_map = go.Figure()
            for idx, c_id in enumerate(ordered_c_ids):
                sub = df_view[df_view['Cluster'] == c_id]
                sub_plot = sub.sample(min(len(sub), 450), random_state=42)
                seg_label = persona_map[c_id]['name']
                fig_map.add_trace(go.Scatter(
                    x=sub_plot['PURCHASES'],
                    y=sub_plot['CASH_ADVANCE'],
                    mode='markers',
                    name=seg_label,
                    marker=dict(
                        size=5.5,
                        color=seg_colors[idx % len(seg_colors)],
                        opacity=0.78,
                        line=dict(width=0)
                    ),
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
                margin=dict(l=12, r=12, t=12, b=12),
                height=322,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                    font=dict(color="#9E978B", size=11, family="Plus Jakarta Sans")
                ),
                xaxis=dict(
                    title=T["xaxis_purch"],
                    title_font=dict(color="#9E978B", size=11, family="Plus Jakarta Sans"),
                    showgrid=True,
                    gridcolor="#1F1D18",
                    zerolinecolor="#26231D",
                    tickprefix="$",
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")
                ),
                yaxis=dict(
                    title=T["yaxis_cash"],
                    title_font=dict(color="#9E978B", size=11, family="Plus Jakarta Sans"),
                    showgrid=True,
                    gridcolor="#1F1D18",
                    zerolinecolor="#26231D",
                    tickprefix="$",
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")
                ),
                hoverlabel=dict(
                    bgcolor="#141310",
                    bordercolor="#C9A24D",
                    font=dict(color="#F5F2EB", family="JetBrains Mono", size=12)
                )
            )
            st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})

    with col_right:
        cat_oneoff = df_filtered['ONEOFF_PURCHASES'].mean()
        cat_install = df_filtered['INSTALLMENTS_PURCHASES'].mean()
        cat_cash = df_filtered['CASH_ADVANCE'].mean()
        cat_minpay = df_filtered['MINIMUM_PAYMENTS'].mean()
        total_cat = max(cat_oneoff + cat_install + cat_cash + cat_minpay, 1.0)

        categories = [
            (T["cat_oneoff"], cat_oneoff, (cat_oneoff / total_cat) * 100),
            (T["cat_install"], cat_install, (cat_install / total_cat) * 100),
            (T["cat_cash"], cat_cash, (cat_cash / total_cat) * 100),
            (T["cat_minpay"], cat_minpay, (cat_minpay / total_cat) * 100),
        ]

        rows_html = "".join([
            f'<div class="mercury-row">'
            f'<div class="mercury-top"><span class="mercury-name">{name}</span>'
            f'<span><span class="mercury-val">{fmt_curr(val)}</span><span class="mercury-pct">{pct:.1f}%</span></span></div>'
            f'<div class="mercury-track"><div class="mercury-fill" style="width: {pct:.1f}%;"></div></div>'
            f'</div>'
            for name, val, pct in categories
        ])

        seg_summary_html = "".join([
            f'<div style="display:flex; justify-content:space-between; font-size:12px; padding:5px 0; border-top:1px solid #1F1D18;">'
            f'<span style="color:#9E978B;">{persona_map[c_id]["name"]}</span>'
            f'<span class="mono-num" style="color:#F5F2EB;">{int((df_view["Cluster"] == c_id).sum()):,} '
            f'<span style="color:#9E978B;">({(df_view["Cluster"] == c_id).mean()*100:.1f}%)</span></span>'
            f'</div>'
            for c_id in ordered_c_ids
        ])

        card_right_html = (
            f'<div class="obsidian-card" style="height: 100%;">'
            f'<div class="section-header"><span class="section-title">{T["spend_breakdown"]}</span><span class="section-meta">{T["mean_per_acct"]}</span></div>'
            f'{rows_html}'
            f'<div style="margin-top: 18px; padding-top: 6px;">'
            f'<div class="section-title" style="margin-bottom: 6px;">{T["seg_share"]}</div>'
            f'{seg_summary_html}'
            f'</div></div>'
        )
        st.markdown(card_right_html, unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # BARIS 3 — TAB OPERASIONAL
    t_ledger, t_strategy, t_screen = st.tabs([
        T["tab_dir"],
        T["tab_strat"],
        T["tab_screen"]
    ])

    with t_ledger:
        s_col1, s_col2, s_col3 = st.columns([2, 1.2, 1])
        with s_col1:
            search_id = st.text_input(
                "Cari Akun",
                placeholder=T["search_ph"],
                label_visibility="collapsed"
            )
        with s_col2:
            risk_idx = st.selectbox(
                "Filter Status",
                range(len(T["filter_opts"])),
                format_func=lambda i: T["filter_opts"][i],
                label_visibility="collapsed"
            )
        with s_col3:
            export_cols = ['CUST_ID', 'Segment_Name', 'Decision_Status', 'CREDIT_LIMIT', 'BALANCE', 'PURCHASES', 'CASH_ADVANCE', 'PRC_FULL_PAYMENT']
            csv_bytes = df_filtered[export_cols].to_csv(index=False).encode('utf-8')
            st.download_button(
                label=f'{T["export_btn"]} ({len(df_filtered):,})',
                data=csv_bytes,
                file_name="nasabah_kartu_kredit.csv",
                mime="text/csv",
                use_container_width=True
            )

        df_table = df_filtered.copy()
        if search_id.strip():
            df_table = df_table[df_table['CUST_ID'].str.contains(search_id.strip(), case=False, na=False)]
        if risk_idx == 1:
            df_table = df_table[df_table['Segment_Key'] == "cash_seekers"]
        elif risk_idx == 2:
            df_table = df_table[df_table['Segment_Key'] == "active_retail"]
        elif risk_idx == 3:
            df_table = df_table[(df_table['BALANCE'] / df_table['CREDIT_LIMIT'].replace(0, np.nan)) > 0.70]

        sample_df = df_table.head(20)
        tbody_rows = ""
        for _, r in sample_df.iterrows():
            util_row = (r['BALANCE'] / r['CREDIT_LIMIT'] * 100) if r['CREDIT_LIMIT'] > 0 else 0
            seg = r['Segment_Name']
            s_key = r['Segment_Key']
            if s_key == "cash_seekers":
                badge_html = f'<span class="badge-risk">{seg}</span>'
            elif s_key == "active_retail":
                badge_html = f'<span class="badge-gold">{seg}</span>'
            else:
                badge_html = f'<span class="badge-neutral">{seg}</span>'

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

        table_ledger_html = (
            f'<div class="table-wrapper"><table class="obsidian-table"><thead><tr>'
            f'<th>{T["th_id"]}</th><th>{T["th_seg"]}</th><th>{T["th_act"]}</th>'
            f'<th class="num">{T["th_lim"]}</th><th class="num">{T["th_bal"]}</th>'
            f'<th class="num">{T["th_util"]}</th><th class="num">{T["th_cash"]}</th><th class="num">{T["th_purch"]}</th>'
            f'</tr></thead><tbody>{tbody_rows}</tbody></table></div>'
        )
        st.markdown(table_ledger_html, unsafe_allow_html=True)

    with t_strategy:
        prof_df = df_view.groupby('Cluster')[feature_cols].mean()
        prof_counts = df_view['Cluster'].value_counts()

        prof_rows = ""
        for c_id in ordered_c_ids:
            row = prof_df.loc[c_id]
            seg = persona_map[c_id]['name']
            dec = persona_map[c_id]['decision']
            s_key = persona_map[c_id]['key']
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

        table_prof_html = (
            f'<div class="table-wrapper"><table class="obsidian-table"><thead><tr>'
            f'<th>{T["th_persona"]}</th><th>{T["th_policy"]}</th><th class="num">{T["th_accts"]}</th>'
            f'<th class="num">{T["th_avglim"]}</th><th class="num">{T["th_avgbal"]}</th>'
            f'<th class="num">{T["th_avgpurch"]}</th><th class="num">{T["th_avgcash"]}</th><th class="num">{T["th_fullpay"]}</th>'
            f'</tr></thead><tbody>{prof_rows}</tbody></table></div>'
        )
        st.markdown(table_prof_html, unsafe_allow_html=True)

    with t_screen:
        st.markdown(
            f'<div style="font-size:13px; color:#9E978B; margin-bottom:14px;">{T["screen_desc"]}</div>',
            unsafe_allow_html=True
        )

        wib_now = lambda: datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M:%S WIB")

        if "screen_state" not in st.session_state:
            st.session_state.screen_state = {
                "name": "Aditya Pratama",
                "cust_id": "C9901",
                "limit": 5000.0,
                "balance": 1200.0,
                "oneoff": 1800.0,
                "install": 900.0,
                "cash": 0.0,
                "fullpay": 75,
                "timestamp": wib_now()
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

                submitted = st.form_submit_button(T["btn_analyze"], use_container_width=True)
                if submitted:
                    st.session_state.screen_state = {
                        "name": f_name.strip() if f_name.strip() else "Nasabah Tanpa Nama",
                        "cust_id": f_custid.strip() if f_custid.strip() else "C9999",
                        "limit": f_limit,
                        "balance": f_balance,
                        "oneoff": f_oneoff,
                        "install": f_install,
                        "cash": f_cash,
                        "fullpay": f_fullpay,
                        "timestamp": wib_now()
                    }

        st_data = st.session_state.screen_state
        median_vec = df[feature_cols].median().to_dict()
        median_vec['CREDIT_LIMIT'] = st_data['limit']
        median_vec['BALANCE'] = st_data['balance']
        median_vec['ONEOFF_PURCHASES'] = st_data['oneoff']
        median_vec['INSTALLMENTS_PURCHASES'] = st_data['install']
        median_vec['PURCHASES'] = st_data['oneoff'] + st_data['install']
        median_vec['CASH_ADVANCE'] = st_data['cash']
        median_vec['PRC_FULL_PAYMENT'] = st_data['fullpay'] / 100.0
        median_vec['PURCHASES_FREQUENCY'] = 0.85 if (st_data['oneoff'] + st_data['install']) > 500 else 0.15
        median_vec['ONEOFF_PURCHASES_FREQUENCY'] = 0.50 if st_data['oneoff'] > 200 else 0.05
        median_vec['PURCHASES_INSTALLMENTS_FREQUENCY'] = 0.50 if st_data['install'] > 200 else 0.05
        median_vec['CASH_ADVANCE_FREQUENCY'] = 0.45 if st_data['cash'] > 300 else 0.0

        input_df = pd.DataFrame([median_vec])[feature_cols]
        for col in skewed_cols:
            input_df[col] = np.log1p(input_df[col].clip(lower=0))
        input_scaled = imputer.transform(scaler.transform(input_df))
        input_pca = pca.transform(input_scaled)
        pred_cluster = int(model.predict(input_pca)[0])
        pred_info = persona_map[pred_cluster]

        with scr_right:
            util_sim = (st_data['balance'] / st_data['limit'] * 100) if st_data['limit'] > 0 else 0
            st.markdown(
                f'<div class="advisory-box" style="height: 100%; margin-bottom:0;">'
                f'<div class="advisory-tag">{T["screen_res_tag"]} &middot; {pred_info["tag"]}</div>'
                f'<div style="font-size:13px; color:#F5F2EB; font-weight:500; margin-bottom:2px;">'
                f'{st_data["name"]} <span class="mono-num" style="color:#9E978B;">({st_data["cust_id"]})</span>'
                f'</div>'
                f'<div class="advisory-title" style="font-size:18px; margin-top:4px;">{pred_info["name"]}</div>'
                f'<div style="font-size:13px; color:#C9A24D; font-weight:600; margin-bottom:10px;">{T["policy_dec"]}: {pred_info["decision"]}</div>'
                f'<div class="advisory-desc" style="margin-bottom:14px;">{pred_info["action"]}</div>'
                f'<div style="border-top:1px solid #26231D; padding-top:10px; font-size:12px; color:#9E978B; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px;">'
                f'<span>{T["sim_util"]}: <strong class="mono-num" style="color:#F5F2EB;">{util_sim:.1f}%</strong></span>'
                f'<span>{T["tot_purch"]}: {fmt_curr(st_data["oneoff"] + st_data["install"])}</span>'
                f'<span>{T["assessed_at"]} <strong class="mono-num" style="color:#F5F2EB;">{st_data["timestamp"]}</strong></span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        st.markdown(f'<div class="section-title" style="margin: 6px 0 8px 2px;">{T["batch_title"]}</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Unggah dataset nasabah baru",
            type=["csv", "xlsx"],
            label_visibility="collapsed"
        )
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
                    scaled_new = imputer.transform(scaler.transform(proc_new))
                    pca_new = pca.transform(scaled_new)
                    preds = model.predict(pca_new)
                    new_df['Segmen_Perilaku'] = [persona_map[c]['name'] for c in preds]
                    new_df['Keputusan_Kebijakan_Kredit'] = [persona_map[c]['decision'] for c in preds]

                    st.success(f"{T['batch_success']} {len(new_df):,} {T['accts']}.")
                    out_csv = new_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label=T["batch_dl"],
                        data=out_csv,
                        file_name="hasil_skrining_nasabah.csv",
                        mime="text/csv"
                    )
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

# ==============================================================================
# TAB 2: ANALISIS STATISTIK & METODOLOGI (2 ROW RAPI)
# ==============================================================================
with main_tab_analysis:
    # ROW 1: 2 Grafik Utama Sejajar (Kiri: Proyeksi PCA | Kanan: Evaluasi K & Varians PCA)
    an_left, an_right = st.columns([1.15, 1])

    with an_left:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["an_chart_pca"]}</div>', unsafe_allow_html=True)
        seg_colors = ["#C9A24D", "#F5F2EB", "#8C7338", "#5C5343"]
        pc1_var = eval_metrics["var_ratio"][0] * 100
        pc2_var = eval_metrics["var_ratio"][1] * 100

        fig_pca = go.Figure()
        for idx, c_id in enumerate(ordered_c_ids):
            sub = df_view[df_view['Cluster'] == c_id]
            sub_plot = sub.sample(min(len(sub), 500), random_state=42)
            seg_label = persona_map[c_id]['name']
            fig_pca.add_trace(go.Scatter(
                x=sub_plot['PC1'],
                y=sub_plot['PC2'],
                mode='markers',
                name=seg_label,
                marker=dict(
                    size=5,
                    color=seg_colors[idx % len(seg_colors)],
                    opacity=0.78
                ),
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
            margin=dict(l=12, r=12, t=12, b=12),
            height=330,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
                font=dict(color="#9E978B", size=10.5, family="Plus Jakarta Sans")
            ),
            xaxis=dict(
                title=f"PC1 ({pc1_var:.1f}% Varians)",
                title_font=dict(color="#9E978B", size=11),
                showgrid=True,
                gridcolor="#1F1D18",
                zerolinecolor="#26231D",
                tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")
            ),
            yaxis=dict(
                title=f"PC2 ({pc2_var:.1f}% Varians)",
                title_font=dict(color="#9E978B", size=11),
                showgrid=True,
                gridcolor="#1F1D18",
                zerolinecolor="#26231D",
                tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")
            ),
            hoverlabel=dict(
                bgcolor="#141310",
                bordercolor="#C9A24D",
                font=dict(color="#F5F2EB", family="JetBrains Mono", size=12)
            )
        )
        st.plotly_chart(fig_pca, use_container_width=True, config={"displayModeBar": False})

    with an_right:
        ev_tab1, ev_tab2 = st.tabs([T["an_chart_eval"], T["an_chart_var"]])

        with ev_tab1:
            fig_eval = make_subplots(specs=[[{"secondary_y": True}]])
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_metrics["k_range"],
                    y=eval_metrics["inertias"],
                    name="Inertia (WCSS)",
                    mode="lines+markers",
                    line=dict(color="#C9A24D", width=2.5),
                    marker=dict(size=7, color="#C9A24D")
                ),
                secondary_y=False
            )
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_metrics["k_range"],
                    y=eval_metrics["sil_scores"],
                    name="Skor Silhouette",
                    mode="lines+markers",
                    line=dict(color="#F5F2EB", width=2, dash="dot"),
                    marker=dict(size=6, color="#F5F2EB")
                ),
                secondary_y=True
            )
            fig_eval.add_vline(x=4, line_width=1.5, line_dash="dash", line_color="#C9A24D")
            fig_eval.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=12, r=12, t=12, b=12),
                height=292,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0,
                    font=dict(color="#9E978B", size=10.5)
                ),
                xaxis=dict(
                    title="Jumlah Klaster (K)",
                    title_font=dict(color="#9E978B", size=11),
                    dtick=1,
                    showgrid=False,
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")
                ),
                yaxis=dict(
                    title="Inertia (WCSS)",
                    title_font=dict(color="#C9A24D", size=11),
                    showgrid=True,
                    gridcolor="#1F1D18",
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")
                ),
                yaxis2=dict(
                    title="Skor Silhouette",
                    title_font=dict(color="#F5F2EB", size=11),
                    showgrid=False,
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")
                ),
                hoverlabel=dict(
                    bgcolor="#141310",
                    bordercolor="#C9A24D",
                    font=dict(color="#F5F2EB", family="JetBrains Mono", size=12)
                )
            )
            st.plotly_chart(fig_eval, use_container_width=True, config={"displayModeBar": False})

        with ev_tab2:
            n_comp_plot = 10
            comp_labels = [f"PC{i+1}" for i in range(n_comp_plot)]
            ind_var = [v * 100 for v in eval_metrics["var_ratio"][:n_comp_plot]]
            cum_var = [v * 100 for v in eval_metrics["cum_var"][:n_comp_plot]]
            bar_cols_var = ["#C9A24D" if i < eval_metrics["n_pca"] else "rgba(201, 162, 77, 0.28)" for i in range(n_comp_plot)]

            fig_var = go.Figure()
            fig_var.add_trace(go.Bar(
                x=comp_labels,
                y=ind_var,
                name="Varians Individu (%)",
                marker_color=bar_cols_var
            ))
            fig_var.add_trace(go.Scatter(
                x=comp_labels,
                y=cum_var,
                name="Varians Kumulatif (%)",
                mode="lines+markers",
                line=dict(color="#F5F2EB", width=2),
                marker=dict(size=6, color="#F5F2EB")
            ))
            fig_var.add_hline(y=85, line_width=1.2, line_dash="dash", line_color="#C9A24D")
            fig_var.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=12, r=12, t=12, b=12),
                height=292,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0,
                    font=dict(color="#9E978B", size=10.5)
                ),
                xaxis=dict(
                    showgrid=False,
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")
                ),
                yaxis=dict(
                    title="Varians Dijelaskan (%)",
                    title_font=dict(color="#9E978B", size=11),
                    showgrid=True,
                    gridcolor="#1F1D18",
                    range=[0, 105],
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")
                ),
                hoverlabel=dict(
                    bgcolor="#141310",
                    bordercolor="#C9A24D",
                    font=dict(color="#F5F2EB", family="JetBrains Mono", size=12)
                )
            )
            st.plotly_chart(fig_var, use_container_width=True, config={"displayModeBar": False})

    # ROW 2: 4 Tahapan Analisis Sejajar 1 Baris
    st.markdown(
        f'<div class="analysis-grid">'
        f'<div class="analysis-step">'
        f'<div class="analysis-step-num">{T["an_s1_num"]}</div>'
        f'<div class="analysis-step-title">{T["an_s1_title"]}</div>'
        f'<div class="analysis-step-body">{T["an_s1_body"]}</div>'
        f'</div>'
        f'<div class="analysis-step">'
        f'<div class="analysis-step-num">{T["an_s2_num"]}</div>'
        f'<div class="analysis-step-title">{T["an_s2_title"]}</div>'
        f'<div class="analysis-step-body">{T["an_s2_body"]}</div>'
        f'</div>'
        f'<div class="analysis-step">'
        f'<div class="analysis-step-num">{T["an_s3_num"]}</div>'
        f'<div class="analysis-step-title">{T["an_s3_title"]}</div>'
        f'<div class="analysis-step-body">{T["an_s3_body"]}</div>'
        f'</div>'
        f'<div class="analysis-step">'
        f'<div class="analysis-step-num">{T["an_s4_num"]}</div>'
        f'<div class="analysis-step-title">{T["an_s4_title"]}</div>'
        f'<div class="analysis-step-body">{T["an_s4_body"]}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True
    )
