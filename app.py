import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timezone, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==============================================================================
# 1. KONFIGURASI HALAMAN & SISTEM TIPOGRAFI (PLUS JAKARTA SANS + JETBRAINS MONO)
# ==============================================================================
st.set_page_config(
    page_title="Credit Card Portfolio & Risk Intelligence",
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

/* Improved Decimal & Currency Contrast (0.8em & #9E978B) */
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

/* Collapsible Expander Override (Obsidian & Gold, Zero Red) */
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
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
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

/* Form Container Styling */
div[data-testid="stForm"] {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 8px !important;
    padding: 18px 20px !important;
}

/* Streamlit Inputs & Dropdowns Overrides */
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

/* Segmented Control (Linear / Stripe Style Pills — Zero Red Leak) */
div[data-testid="stSegmentedControl"] {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 6px !important;
    padding: 2px !important;
}
div[data-testid="stSegmentedControl"] button {
    background-color: transparent !important;
    color: #9E978B !important;
    border: none !important;
    border-radius: 4px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    padding: 4px 10px !important;
    white-space: nowrap !important;
}
div[data-testid="stSegmentedControl"] button[aria-checked="true"],
div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {
    background-color: #2A2418 !important;
    color: #C9A24D !important;
    border: 1px solid #4A3E24 !important;
    font-weight: 600 !important;
}

/* Fallback Radio Override (Single-line Horizontal Pills, Zero Red Dot) */
div[role="radiogroup"] {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 6px !important;
    padding: 3px !important;
    gap: 2px !important;
    flex-wrap: nowrap !important;
    display: inline-flex !important;
}
div[role="radiogroup"] label {
    background-color: transparent !important;
    padding: 4px 9px !important;
    border-radius: 4px !important;
    margin: 0 !important;
    white-space: nowrap !important;
}
div[role="radiogroup"] label[data-checked="true"],
div[role="radiogroup"] label:has(input:checked) {
    background-color: #2A2418 !important;
    border: 1px solid #4A3E24 !important;
}
div[role="radiogroup"] label p {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    color: #F5F2EB !important;
}
div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

/* Buttons */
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
# 2. KAMUS DWIBAHASA (EN / ID)
# ==============================================================================
TEXT = {
    "EN": {
        "title": "Credit Card Usage &amp; Risk Intelligence",
        "subtitle": "Behavioral Portfolio Telemetry &middot; <span class='mono-num'>8,950</span> Active Cardholders",
        "intro_tag": "Quick Guide & Dashboard Controls",
        "intro_desc": "Designed for <strong>Credit Risk Analysts &amp; Bank Portfolio Managers</strong> to monitor cardholder spending behavior, detect high-risk cash advance dependency, and evaluate credit limit eligibility across 8,950 accounts.",
        "intro_c1": "<strong>Time Horizon (7D / 30D / Cycle / YTD):</strong> Switches metric &amp; chart windows across 7-day, 30-day, 45-day billing cycle, or annual views.",
        "intro_c2": "<strong>Segment Filter:</strong> Isolates KPIs, expenditure trends, and recommended bank policies for each behavioral customer persona.",
        "intro_c3": "<strong>Account Directory &amp; Export:</strong> Search specific cardholder IDs, filter high-risk accounts, and download targeted CSV lists.",
        "intro_c4": "<strong>Credit Screening Tab:</strong> Evaluate individual or batch cardholder profiles to determine limit increases or risk holds.",
        "all_segments": "All Cardholders (Portfolio)",
        "rec_action_prefix": "RECOMMENDED ACTION",
        "accounts_label": "Accounts",
        "of_portfolio": "of Portfolio",
        "kpi_util": "Credit Utilization",
        "util_high": "High Utilization Watch",
        "util_ok": "Healthy Exposure",
        "accts": "accts",
        "kpi_bal": "Statement Balance",
        "period_spend": "Period Spend",
        "kpi_avail": "Available Credit",
        "mean_limit": "Mean Credit Limit",
        "kpi_fullpay": "Full Payment Discipline",
        "next_cutoff": "Next Billing Cutoff",
        "tab_trend": "EXPENDITURE TREND",
        "tab_map": "RETAIL SPEND VS. CASH ADVANCE MAP",
        "vol_title": "Transaction Volume",
        "period_total": "Period Mean Total",
        "xaxis_purch": "Total Retail Purchases ($)",
        "yaxis_cash": "Cash Advance Drawn ($)",
        "spend_breakdown": "Spend Breakdown",
        "mean_per_acct": "Mean / Account",
        "cat_oneoff": "One-Off Retail Purchases",
        "cat_install": "Installment Plans",
        "cat_cash": "Cash Advance Disbursement",
        "cat_minpay": "Minimum Payment Obligations",
        "seg_share": "Portfolio Segment Share",
        "tab_dir": "ACCOUNT DIRECTORY & EXPORT",
        "tab_strat": "SEGMENT STRATEGY MATRIX",
        "tab_screen": "CUSTOMER CREDIT SCREENING",
        "search_ph": "Search by Account ID (e.g. C10001)...",
        "filter_opts": ["All Risk Status", "High Risk Only", "Eligible for Limit Increase", "High Utilization (>70%)"],
        "export_btn": "Export Segment CSV",
        "no_match": "No matching accounts found for the current filter.",
        "th_id": "Account ID",
        "th_seg": "Behavioral Segment",
        "th_act": "Recommended Action",
        "th_lim": "Credit Limit",
        "th_bal": "Statement Balance",
        "th_util": "Utilization",
        "th_cash": "Cash Advance",
        "th_purch": "Total Purchases",
        "th_persona": "Customer Persona",
        "th_policy": "Credit Policy Action",
        "th_accts": "Accounts",
        "th_avglim": "Avg Limit",
        "th_avgbal": "Avg Balance",
        "th_avgpurch": "Avg Purchases",
        "th_avgcash": "Avg Cash Advance",
        "th_fullpay": "Full Pay %",
        "screen_desc": "Enter a cardholder's identity and 3–6 month behavioral figures below, then click <strong>Run Credit Screening</strong> to generate a credit limit &amp; risk recommendation.",
        "single_title": "SINGLE ACCOUNT BEHAVIORAL ASSESSMENT",
        "in_name": "Cardholder Full Name",
        "in_custid": "Customer / Account ID",
        "in_limit": "Credit Limit ($)",
        "in_bal": "Current Balance ($)",
        "in_oneoff": "One-Off Purchases ($)",
        "in_install": "Installment Purchases ($)",
        "in_cash": "Cash Advance ($)",
        "in_fullpay": "Full Payment Ratio (%)",
        "btn_analyze": "Run Credit Screening",
        "screen_res_tag": "SCREENING RESULT",
        "policy_dec": "Policy Decision",
        "sim_util": "Simulated Utilization",
        "tot_purch": "Total Purchases",
        "assessed_at": "Assessed at",
        "batch_title": "Batch Portfolio Screening (Upload CSV / Excel)",
        "batch_success": "Successfully screened",
        "batch_dl": "Download Screened Results (.csv)",
        "missing_cols": "Missing required columns"
    },
    "ID": {
        "title": "Intelijen Penggunaan &amp; Risiko Kartu Kredit",
        "subtitle": "Telemetri Perilaku Portofolio &middot; <span class='mono-num'>8.950</span> Pemegang Kartu Aktif",
        "intro_tag": "Panduan Singkat & Fungsi Kontrol Dashboard",
        "intro_desc": "Dirancang untuk <strong>Analis Risiko Kredit &amp; Manajemen Portofolio Bank</strong> guna memantau pola belanja nasabah, mendeteksi risiko ketergantungan tarik tunai, serta menilai kelayakan limit kredit dari 8.950 akun.",
        "intro_c1": "<strong>Rentang Waktu (7D / 30D / Cycle / YTD):</strong> Mengubah skala evaluasi ke 7 hari, 30 hari, siklus tagihan 45 hari, atau akumulasi tahunan (12 bulan).",
        "intro_c2": "<strong>Filter Segmen Nasabah:</strong> Menyaring seluruh KPI, grafik tren, dan rekomendasi kebijakan bank sesuai persona perilaku nasabah.",
        "intro_c3": "<strong>Direktori &amp; Ekspor CSV:</strong> Mencari ID nasabah tertentu, menyaring akun berisiko tinggi, dan mengunduh daftar target tindak lanjut.",
        "intro_c4": "<strong>Tab Skrining Kredit:</strong> Menguji kelayakan kenaikan limit atau penahanan risiko untuk nasabah individu maupun unggahan massal.",
        "all_segments": "Semua Pemegang Kartu (Portofolio)",
        "rec_action_prefix": "REKOMENDASI TINDAKAN",
        "accounts_label": "Akun",
        "of_portfolio": "dari Portofolio",
        "kpi_util": "Utilisasi Limit Kredit",
        "util_high": "Pantauan Utilisasi Tinggi",
        "util_ok": "Eksposur Sehat",
        "accts": "akun",
        "kpi_bal": "Saldo Tagihan Periode",
        "period_spend": "Belanja Periode",
        "kpi_avail": "Sisa Limit Tersedia",
        "mean_limit": "Rata-rata Limit Kredit",
        "kpi_fullpay": "Kedisiplinan Bayar Penuh",
        "next_cutoff": "Tutup Buku Berikutnya",
        "tab_trend": "TREN PENGELUARAN",
        "tab_map": "PETA BELANJA RITEL VS. TARIK TUNAI",
        "vol_title": "Volume Transaksi",
        "period_total": "Rata-rata Total Periode",
        "xaxis_purch": "Total Belanja Ritel ($)",
        "yaxis_cash": "Penarikan Tunai ($)",
        "spend_breakdown": "Rincian Pengeluaran",
        "mean_per_acct": "Rata-rata / Akun",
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
        "screen_desc": "Masukkan identitas dan data transaksi 3–6 bulan nasabah di bawah ini, lalu klik tombol <strong>Analisis Kelayakan</strong> untuk memproses keputusan kredit.",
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
        "missing_cols": "Kolom wajib berikut tidak ditemukan"
    }
}

# ==============================================================================
# 3. LOAD DATA, STANDARDIZED MODEL & BILINGUAL PERSONA MAPPING
# ==============================================================================
@st.cache_data
def load_data():
    return pd.read_excel("CC_GENERAL_Clean_Clustered.xlsx")

df = load_data()
feature_cols = [c for c in df.columns if c not in ['CUST_ID', 'Cluster_KMeans', 'Cluster_Hierarchical']]

skewed_cols = [
    'BALANCE', 'PURCHASES', 'ONEOFF_PURCHASES', 'INSTALLMENTS_PURCHASES',
    'CASH_ADVANCE', 'CASH_ADVANCE_TRX', 'PURCHASES_TRX', 'CREDIT_LIMIT',
    'PAYMENTS', 'MINIMUM_PAYMENTS'
]

@st.cache_resource
def build_production_model(df_in):
    df_proc = df_in[feature_cols].copy()
    for col in skewed_cols:
        df_proc[col] = np.log1p(df_proc[col])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_proc)

    model = KMeans(n_clusters=4, init='k-means++', n_init=15, random_state=42)
    labels = model.fit_predict(X_scaled)

    df_labeled = df_in.copy()
    df_labeled['Cluster'] = labels

    summary = df_labeled.groupby('Cluster')[['PURCHASES', 'CASH_ADVANCE', 'BALANCE', 'CREDIT_LIMIT', 'PRC_FULL_PAYMENT']].mean()

    remaining = set(summary.index)
    persona_map = {}

    c_cash = summary.loc[list(remaining), 'CASH_ADVANCE'].idxmax()
    persona_map[c_cash] = {
        "key": "cash_seekers",
        "EN": {
            "name": "Cash Advance Seekers",
            "tag": "HIGH CREDIT RISK",
            "decision": "Hold Limit & Restrict Cash Advance",
            "action": "Cardholders in this segment primarily use their credit limit for emergency cash withdrawals with low full-payment discipline. Freeze automatic limit increases, tighten cash advance caps, and trigger H-3 payment reminders."
        },
        "ID": {
            "name": "Pemburu Tarik Tunai",
            "tag": "RISIKO KREDIT TINGGI",
            "decision": "Tahan Limit & Batasi Tarik Tunai",
            "action": "Nasabah pada segmen ini dominan menggunakan limit kartu untuk tarik tunai darurat dengan rasio pelunasan penuh rendah. Tahan kenaikan limit otomatis, perketat batas tarik tunai, dan aktifkan pengingat jatuh tempo H-3."
        }
    }
    remaining.remove(c_cash)

    c_retail = summary.loc[list(remaining), 'PURCHASES'].idxmax()
    persona_map[c_retail] = {
        "key": "active_retail",
        "EN": {
            "name": "Active Retail Spenders",
            "tag": "PRIME GROWTH SEGMENT",
            "decision": "Eligible · Auto Credit Limit Increase",
            "action": "Healthiest and most productive segment with frequent retail and installment purchases alongside disciplined full payments. Eligible for credit limit increases, merchant cashback, or card tier upgrades."
        },
        "ID": {
            "name": "Pembelanja Ritel Aktif",
            "tag": "SEGMEN PERTUMBUHAN UTAMA",
            "decision": "Layak · Kenaikan Limit Otomatis",
            "action": "Segmen paling sehat dan produktif dengan frekuensi belanja ritel serta cicilan tinggi dan riwayat pembayaran disiplin. Layak diberikan kenaikan limit kredit, cashback merchant, atau upgrade tier kartu."
        }
    }
    remaining.remove(c_retail)

    c_revolver = summary.loc[list(remaining), 'BALANCE'].idxmax()
    persona_map[c_revolver] = {
        "key": "high_revolvers",
        "EN": {
            "name": "High-Limit Revolvers",
            "tag": "CORE INTEREST GENERATOR",
            "decision": "Maintain Limit · Offer 0% Installment",
            "action": "High-purchasing-power cardholders carrying recurring balances that generate core interest revenue. Maintain current credit limits and offer low-rate installment conversion plans to sustain smooth repayment."
        },
        "ID": {
            "name": "Pengguna Limit Tinggi & Cicilan",
            "tag": "PENGHASIL BUNGA UTAMA",
            "decision": "Pertahankan Limit · Tawarkan Cicilan 0%",
            "action": "Nasabah berdaya beli besar dengan saldo mengendap rutin yang menjadi sumber utama pendapatan bunga bank. Pertahankan limit saat ini dan tawarkan program konversi cicilan bunga ringan untuk menjaga kelancaran arus bayar."
        }
    }
    remaining.remove(c_revolver)

    c_dormant = list(remaining)[0]
    persona_map[c_dormant] = {
        "key": "dormant",
        "EN": {
            "name": "Low-Activity / Dormant",
            "tag": "RETENTION WATCHLIST",
            "decision": "Hold Limit · Trigger Activation Promo",
            "action": "Passive cardholders with minimal transaction volume and low balances, presenting elevated account churn risk. Deploy targeted daily F&B or e-commerce cashback promos to stimulate card reactivation."
        },
        "ID": {
            "name": "Nasabah Pasif / Dormant",
            "tag": "PANTAUAN RETENSI",
            "decision": "Tahan Limit · Kirim Promo Aktivasi",
            "action": "Nasabah pasif dengan volume transaksi rendah dan saldo minimal sehingga berpotensi menutup kartu (churn). Kirimkan promo diskon transaksi harian F&B atau e-commerce untuk mendorong keaktifan kartu."
        }
    }

    return df_labeled, scaler, model, persona_map

df_view, scaler, model, persona_map = build_production_model(df)

# ==============================================================================
# 4. HEADER BAR (SINGLE-LINE SEGMENTED PILLS + COLLAPSIBLE GUIDE)
# ==============================================================================
h_left, h_period, h_seg, h_lang = st.columns([2.1, 1.45, 1.45, 0.65])

with h_lang:
    if hasattr(st, "segmented_control"):
        lang = st.segmented_control("Language", ["EN", "ID"], default="EN", label_visibility="collapsed")
        if not lang:
            lang = "EN"
    else:
        lang = st.radio("Language", ["EN", "ID"], index=0, horizontal=True, label_visibility="collapsed")

T = TEXT[lang]

df_view['Segment_Key'] = df_view['Cluster'].map(lambda c: persona_map[c]['key'])
df_view['Segment_Name'] = df_view['Cluster'].map(lambda c: persona_map[c][lang]['name'])
df_view['Decision_Status'] = df_view['Cluster'].map(lambda c: persona_map[c][lang]['decision'])

with h_left:
    st.markdown(
        f'<div style="padding-top: 2px;">'
        f'<div class="page-title">{T["title"]}</div>'
        f'<div class="page-subtitle">{T["subtitle"]}</div>'
        f'</div>',
        unsafe_allow_html=True
    )

with h_period:
    if hasattr(st, "segmented_control"):
        period_filter = st.segmented_control("Periode", ["7D", "30D", "Cycle", "YTD"], default="30D", label_visibility="collapsed")
        if not period_filter:
            period_filter = "30D"
    else:
        period_filter = st.radio("Periode", ["7D", "30D", "Cycle", "YTD"], index=1, horizontal=True, label_visibility="collapsed")

with h_seg:
    ordered_c_ids = sorted(persona_map.keys())
    segment_options = [T["all_segments"]] + [persona_map[c][lang]['name'] for c in ordered_c_ids]
    selected_segment = st.selectbox("Customer Segment", segment_options, label_visibility="collapsed")

st.markdown("<hr>", unsafe_allow_html=True)

# Panduan Singkat dalam Expander Tertutup Default agar KPI & Grafik Langsung Terlihat Utuh
with st.expander(T["intro_tag"], expanded=False):
    st.markdown(
        f'<div class="intro-body">{T["intro_desc"]}</div>'
        f'<div class="intro-grid">'
        f'<div class="intro-item">{T["intro_c1"]}</div>'
        f'<div class="intro-item">{T["intro_c2"]}</div>'
        f'<div class="intro-item">{T["intro_c3"]}</div>'
        f'<div class="intro-item">{T["intro_c4"]}</div>'
        f'</div>',
        unsafe_allow_html=True
    )

if selected_segment != T["all_segments"]:
    df_filtered = df_view[df_view['Segment_Name'] == selected_segment].copy()
    active_c = df_filtered['Cluster'].iloc[0]
    info = persona_map[active_c][lang]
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

period_cfg = {
    "7D":    {"spend_mult": 0.25, "bal_mult": 0.35, "bars": 7,  "freq": "D",  "fmt": "%a %d", "label": "7D"},
    "30D":   {"spend_mult": 1.00, "bal_mult": 1.00, "bars": 30, "freq": "D",  "fmt": "%b %d", "label": "30D"},
    "Cycle": {"spend_mult": 1.50, "bal_mult": 1.15, "bars": 15, "freq": "3D", "fmt": "%b %d", "label": "45D CYCLE"},
    "YTD":   {"spend_mult": 12.0, "bal_mult": 1.05, "bars": 12, "freq": "MS", "fmt": "%b %y", "label": "YTD (12M)"}
}[period_filter]

# ==============================================================================
# 5. ROW 1 — 4 KPI CARDS
# ==============================================================================
avg_balance = df_filtered['BALANCE'].mean() * period_cfg["bal_mult"]
avg_limit = df_filtered['CREDIT_LIMIT'].mean()
util_pct = min(((df_filtered['BALANCE'].mean() * period_cfg["bal_mult"]) / avg_limit) * 100, 100.0) if avg_limit > 0 else 0.0
avail_credit = max(avg_limit - avg_balance, 0.0)
period_spend = df_filtered['PURCHASES'].mean() * period_cfg["spend_mult"]
full_pay_rate = df_filtered['PRC_FULL_PAYMENT'].mean() * 100

util_status = T["util_high"] if util_pct > 65 else T["util_ok"]
util_whole, util_dec = f"{util_pct:.1f}".split(".")
fp_whole, fp_dec = f"{full_pay_rate:.1f}".split(".")

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        f'<div class="obsidian-card">'
        f'<div class="kpi-label">{T["kpi_util"]} &middot; <span class="mono-num">{period_filter}</span></div>'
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
        f'<div class="kpi-sub">{T["period_spend"]}: {fmt_curr(period_spend, highlight_gold=True)} (<span class="mono-num">{period_filter}</span>)</div>'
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
        f'<div class="kpi-sub">{T["next_cutoff"]}: <span class="mono-num" style="color:#F5F2EB;">Dec 28, 2026</span></div>'
        f'</div>',
        unsafe_allow_html=True
    )

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 6. ROW 2 — SPLIT GRID (2:1) DENGAN PEAK BAR HIGHLIGHTING
# ==============================================================================
col_left, col_right = st.columns([2, 1])

with col_left:
    chart_tab1, chart_tab2 = st.tabs([f'{T["tab_trend"]} ({period_cfg["label"]})', T["tab_map"]])

    with chart_tab1:
        dates = pd.date_range(end="2026-12-10", periods=period_cfg["bars"], freq=period_cfg["freq"])
        total_period_vol = (df_filtered['PURCHASES'].mean() + df_filtered['CASH_ADVANCE'].mean()) * period_cfg["spend_mult"]
        base_bar = total_period_vol / period_cfg["bars"]

        # Kurva fluktuasi organik dengan puncak siklus & kenaikan akhir periode
        rng = np.random.default_rng(42 + period_cfg["bars"])
        organic_noise = rng.normal(1.0, 0.16, size=period_cfg["bars"])
        day_effect = np.array([1.18 if d.weekday() in (4, 5) else 0.94 for d in dates])
        raw_weights = np.clip(organic_noise * day_effect, 0.55, 1.55)
        bar_vals = (base_bar * raw_weights / raw_weights.mean()).tolist()

        # Sorot batang tertinggi (peak) dan batang terakhir dengan emas penuh (#C9A24D)
        peak_idx = int(np.argmax(bar_vals))
        last_idx = len(bar_vals) - 1
        bar_colors = [
            "#C9A24D" if i in (peak_idx, last_idx) else "rgba(201, 162, 77, 0.36)"
            for i in range(len(bar_vals))
        ]

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=dates.strftime(period_cfg["fmt"]),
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
            bargap=0.35,
            xaxis=dict(
                showgrid=False,
                tickfont=dict(color="#9E978B", size=11, family="JetBrains Mono"),
                nticks=min(period_cfg["bars"], 12),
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
        st.markdown('<div class="obsidian-card" style="padding: 12px 14px;">', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-header" style="padding: 4px 6px 0 6px;">'
            f'<span class="section-title">{T["vol_title"]} &middot; <span class="mono-num">{period_cfg["label"]}</span></span>'
            f'<span class="section-meta">{T["period_total"]}: {fmt_curr(sum(bar_vals))}</span>'
            f'</div>',
            unsafe_allow_html=True
        )
        st.plotly_chart(fig_trend, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    with chart_tab2:
        seg_colors = ["#C9A24D", "#F5F2EB", "#8C7338", "#5C5343"]
        fig_map = go.Figure()
        for idx, c_id in enumerate(ordered_c_ids):
            sub = df_view[df_view['Cluster'] == c_id]
            sub_plot = sub.sample(min(len(sub), 450), random_state=42)
            seg_label = persona_map[c_id][lang]['name']
            fig_map.add_trace(go.Scatter(
                x=sub_plot['PURCHASES'] * period_cfg["spend_mult"],
                y=sub_plot['CASH_ADVANCE'] * period_cfg["spend_mult"],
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
                title=f'{T["xaxis_purch"]} [{period_filter}]',
                title_font=dict(color="#9E978B", size=11, family="Plus Jakarta Sans"),
                showgrid=True,
                gridcolor="#1F1D18",
                zerolinecolor="#26231D",
                tickprefix="$",
                tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")
            ),
            yaxis=dict(
                title=f'{T["yaxis_cash"]} [{period_filter}]',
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
        st.markdown('<div class="obsidian-card" style="padding: 12px 14px;">', unsafe_allow_html=True)
        st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    cat_oneoff = df_filtered['ONEOFF_PURCHASES'].mean() * period_cfg["spend_mult"]
    cat_install = df_filtered['INSTALLMENTS_PURCHASES'].mean() * period_cfg["spend_mult"]
    cat_cash = df_filtered['CASH_ADVANCE'].mean() * period_cfg["spend_mult"]
    cat_minpay = df_filtered['MINIMUM_PAYMENTS'].mean() * period_cfg["spend_mult"]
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
        f'<span style="color:#9E978B;">{persona_map[c_id][lang]["name"]}</span>'
        f'<span class="mono-num" style="color:#F5F2EB;">{int((df_view["Cluster"] == c_id).sum()):,} '
        f'<span style="color:#9E978B;">({(df_view["Cluster"] == c_id).mean()*100:.1f}%)</span></span>'
        f'</div>'
        for c_id in ordered_c_ids
    ])

    card_right_html = (
        f'<div class="obsidian-card" style="height: 100%;">'
        f'<div class="section-header"><span class="section-title">{T["spend_breakdown"]} &middot; <span class="mono-num">{period_filter}</span></span><span class="section-meta">{T["mean_per_acct"]}</span></div>'
        f'{rows_html}'
        f'<div style="margin-top: 18px; padding-top: 6px;">'
        f'<div class="section-title" style="margin-bottom: 6px;">{T["seg_share"]}</div>'
        f'{seg_summary_html}'
        f'</div></div>'
    )
    st.markdown(card_right_html, unsafe_allow_html=True)

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 7. ROW 3 — OPERATIONAL WORKSPACE TABS
# ==============================================================================
t_ledger, t_strategy, t_screen = st.tabs([
    T["tab_dir"],
    T["tab_strat"],
    T["tab_screen"]
])

with t_ledger:
    s_col1, s_col2, s_col3 = st.columns([2, 1.2, 1])
    with s_col1:
        search_id = st.text_input(
            "Search Account",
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
            file_name=f"cardholders_{lang.lower()}.csv",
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
        seg = persona_map[c_id][lang]['name']
        dec = persona_map[c_id][lang]['decision']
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
                    "name": f_name.strip() if f_name.strip() else "Unnamed Applicant",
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
        input_df[col] = np.log1p(input_df[col])
    input_scaled = scaler.transform(input_df)
    pred_cluster = int(model.predict(input_scaled)[0])
    pred_info = persona_map[pred_cluster][lang]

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
        "Upload new cardholder dataset",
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
                proc_new = new_df[feature_cols].fillna(df[feature_cols].median()).copy()
                for col in skewed_cols:
                    proc_new[col] = np.log1p(proc_new[col].clip(lower=0))
                scaled_new = scaler.transform(proc_new)
                preds = model.predict(scaled_new)
                new_df['Assigned_Segment'] = [persona_map[c][lang]['name'] for c in preds]
                new_df['Credit_Policy_Decision'] = [persona_map[c][lang]['decision'] for c in preds]

                st.success(f"{T['batch_success']} {len(new_df):,} {T['accts']}.")
                out_csv = new_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label=T["batch_dl"],
                    data=out_csv,
                    file_name=f"screened_cardholders_{lang.lower()}.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Error: {e}")
