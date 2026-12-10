import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==============================================================================
# 1. KONFIGURASI HALAMAN & SISTEM DESAIN (OBSIDIAN & BRUSHED GOLD)
# ==============================================================================
st.set_page_config(
    page_title="Credit Card Portfolio & Risk Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp {
    background-color: #0C0B09 !important;
    color: #F5F2EB !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    font-variant-numeric: tabular-nums !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1360px !important;
}

hr {
    border: none !important;
    border-top: 1px solid #26231D !important;
    margin: 1.25rem 0 !important;
}

/* Flat Obsidian Card with 1px Hairline Border */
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

/* Advisory Action Banner */
.advisory-box {
    background-color: #141310;
    border: 1px solid #4A3E24;
    border-left: 3px solid #C9A24D;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 16px;
}
.advisory-tag {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #C9A24D;
    margin-bottom: 4px;
}
.advisory-title {
    font-size: 15px;
    font-weight: 600;
    color: #F5F2EB;
    margin-bottom: 6px;
}
.advisory-desc {
    font-size: 13px;
    color: #8C8578;
    line-height: 1.5;
}

/* KPI Typography */
.kpi-label {
    font-size: 11px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #8C8578;
    margin-bottom: 8px;
}
.kpi-value {
    font-size: 28px;
    font-weight: 600;
    color: #F5F2EB;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}
.kpi-sub {
    font-size: 12px;
    color: #8C8578;
    margin-top: 8px;
    font-variant-numeric: tabular-nums;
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

/* Section Headers */
.section-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
}
.section-title {
    font-size: 11px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #8C8578;
}
.section-meta {
    font-size: 12px;
    color: #8C8578;
    font-variant-numeric: tabular-nums;
}

/* Mercury Horizontal Progress Bars */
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
    font-weight: 400;
}
.mercury-val {
    color: #F5F2EB;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
}
.mercury-pct {
    color: #8C8578;
    font-size: 12px;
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
    border-radius: 2px;
}

/* Clean Table */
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
    font-variant-numeric: tabular-nums;
}
table.obsidian-table thead th {
    text-align: left;
    font-size: 11px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #8C8578;
    padding: 12px 16px;
    border-bottom: 1px solid #26231D;
    background-color: #141310;
}
table.obsidian-table thead th.num,
table.obsidian-table tbody td.num {
    text-align: right;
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

/* Status & Persona Badges */
.badge-gold {
    display: inline-block;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 500;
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
    color: #8C8578;
    background-color: #1A1814;
    border: 1px solid #26231D;
    border-radius: 4px;
}
.badge-risk {
    display: inline-block;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 500;
    color: #E07A5F;
    background-color: #211512;
    border: 1px solid #4D2A22;
    border-radius: 4px;
}

/* Streamlit Inputs & Buttons Overrides */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 6px !important;
    color: #F5F2EB !important;
    font-size: 13px !important;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
    border-color: #4A3E24 !important;
}
input {
    color: #F5F2EB !important;
}
div[role="radiogroup"] {
    background-color: #141310;
    border: 1px solid #26231D;
    border-radius: 6px;
    padding: 3px;
    gap: 2px;
}
div[role="radiogroup"] label {
    background-color: transparent !important;
    padding: 4px 10px !important;
    border-radius: 4px !important;
    margin: 0 !important;
}
div[role="radiogroup"] label[data-checked="true"] {
    background-color: #2A2418 !important;
    border: 1px solid #4A3E24 !important;
}
div[role="radiogroup"] label p {
    font-size: 12px !important;
    color: #F5F2EB !important;
}
div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

/* Download & Action Buttons */
.stDownloadButton button, .stButton button {
    background-color: #141310 !important;
    color: #C9A24D !important;
    border: 1px solid #4A3E24 !important;
    border-radius: 6px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    padding: 6px 14px !important;
    transition: background-color 0.15s ease;
}
.stDownloadButton button:hover, .stButton button:hover {
    background-color: #2A2418 !important;
    border-color: #C9A24D !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-size: 12px !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    color: #8C8578 !important;
    background-color: transparent !important;
    padding: 8px 14px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #C9A24D !important;
    border-bottom-color: #C9A24D !important;
}
div[data-baseweb="tab-border"] {
    background-color: #26231D !important;
}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. LOAD DATA, STANDARDIZED MODEL & PERSONA MAPPING ENGINE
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

    # Model standar produksi terkunci pada K-Means (k=4) agar konsisten bagi tim bisnis
    model = KMeans(n_clusters=4, init='k-means++', n_init=15, random_state=42)
    labels = model.fit_predict(X_scaled)

    df_labeled = df_in.copy()
    df_labeled['Cluster'] = labels

    # Pemetaan Persona Bisnis Otomatis berdasarkan karakteristik centroid masing-masing klaster
    summary = df_labeled.groupby('Cluster')[['PURCHASES', 'CASH_ADVANCE', 'BALANCE', 'CREDIT_LIMIT', 'PRC_FULL_PAYMENT']].mean()

    remaining = set(summary.index)
    persona_map = {}

    # 1. Klaster dengan Cash Advance tertinggi -> Cash Advance Seekers (High Risk)
    c_cash = summary.loc[list(remaining), 'CASH_ADVANCE'].idxmax()
    persona_map[c_cash] = {
        "name": "Cash Advance Seekers",
        "tag": "HIGH CREDIT RISK",
        "decision": "Hold Limit & Restrict Cash Advance",
        "action": "Nasabah pada segmen ini dominan menggunakan limit kartu untuk tarik tunai darurat dengan rasio pelunasan penuh rendah. Tahan kenaikan limit otomatis, perketat batas tarik tunai, dan aktifkan pengingat jatuh tempo H-3."
    }
    remaining.remove(c_cash)

    # 2. Klaster dengan Purchases tertinggi -> Active Retail & Full Payers
    c_retail = summary.loc[list(remaining), 'PURCHASES'].idxmax()
    persona_map[c_retail] = {
        "name": "Active Retail Spenders",
        "tag": "PRIME GROWTH SEGMENT",
        "decision": "Eligible · Auto Credit Limit Increase",
        "action": "Segmen paling sehat dan produktif dengan frekuensi belanja ritel serta cicilan tinggi dan riwayat pembayaran disiplin. Layak diberikan kenaikan limit kredit, cashback merchant, atau upgrade tier kartu."
    }
    remaining.remove(c_retail)

    # 3. Dari 2 klaster tersisa, yang Balance & Limit-nya lebih tinggi -> High-Limit Revolvers
    c_revolver = summary.loc[list(remaining), 'BALANCE'].idxmax()
    persona_map[c_revolver] = {
        "name": "High-Limit Revolvers",
        "tag": "CORE INTEREST GENERATOR",
        "decision": "Maintain Limit · Offer 0% Installment",
        "action": "Nasabah berdaya beli besar dengan saldo mengendap rutin yang menjadi sumber utama pendapatan bunga bank. Pertahankan limit saat ini dan tawarkan program konversi cicilan bunga ringan untuk menjaga kelancaran arus bayar."
    }
    remaining.remove(c_revolver)

    # 4. Klaster terakhir -> Low-Activity / Dormant Users
    c_dormant = list(remaining)[0]
    persona_map[c_dormant] = {
        "name": "Low-Activity / Dormant",
        "tag": "RETENTION WATCHLIST",
        "decision": "Hold Limit · Trigger Activation Promo",
        "action": "Nasabah pasif dengan volume transaksi rendah dan saldo minimal sehingga berpotensi menutup kartu (churn). Kirimkan promo diskon transaksi harian F&B atau e-commerce untuk mendorong keaktifan kartu."
    }

    return df_labeled, scaler, model, persona_map

df_view, scaler, model, persona_map = build_production_model(df)
df_view['Segment_Name'] = df_view['Cluster'].map(lambda c: persona_map[c]['name'])
df_view['Decision_Status'] = df_view['Cluster'].map(lambda c: persona_map[c]['decision'])

# ==============================================================================
# 3. HEADER BAR (JUDUL, FILTER PERIODE, & FILTER SEGMEN BISNIS)
# ==============================================================================
h_left, h_mid, h_right = st.columns([2.3, 1.5, 1.5])

with h_left:
    st.markdown(
        '<div style="padding-top: 2px;">'
        '<div style="font-size: 18px; font-weight: 600; color: #F5F2EB; letter-spacing: -0.01em;">Credit Card Usage &amp; Risk Intelligence</div>'
        '<div style="font-size: 12px; color: #8C8578; margin-top: 2px;">Behavioral Portfolio Telemetry &middot; 8,950 Active Cardholders</div>'
        '</div>',
        unsafe_allow_html=True
    )

with h_mid:
    period_filter = st.radio(
        "Periode",
        ["7D", "30D", "Billing Cycle", "YTD"],
        index=1,
        horizontal=True,
        label_visibility="collapsed"
    )

with h_right:
    segment_names = ["All Cardholders (Portfolio)"] + [persona_map[c]['name'] for c in sorted(persona_map.keys())]
    selected_segment = st.selectbox(
        "Customer Segment",
        segment_names,
        label_visibility="collapsed"
    )

st.markdown("<hr>", unsafe_allow_html=True)

# Filter Data berdasarkan Segmen Terpilih
if selected_segment != "All Cardholders (Portfolio)":
    df_filtered = df_view[df_view['Segment_Name'] == selected_segment].copy()
    active_c = df_filtered['Cluster'].iloc[0]
    info = persona_map[active_c]
    st.markdown(
        f'<div class="advisory-box">'
        f'<div class="advisory-tag">{info["tag"]} &middot; RECOMMENDED ACTION: {info["decision"]}</div>'
        f'<div class="advisory-title">{info["name"]} ({len(df_filtered):,} Accounts &middot; {len(df_filtered)/len(df_view)*100:.1f}% of Portfolio)</div>'
        f'<div class="advisory-desc">{info["action"]}</div>'
        f'</div>',
        unsafe_allow_html=True
    )
else:
    df_filtered = df_view.copy()

period_scale = {"7D": 0.25, "30D": 1.0, "Billing Cycle": 1.0, "YTD": 12.0}[period_filter]

# ==============================================================================
# 4. ROW 1 — 4 KPI CARDS (OBSIDIAN & BRUSHED GOLD)
# ==============================================================================
avg_balance = df_filtered['BALANCE'].mean() * (0.3 if period_filter == "7D" else 1.0)
avg_limit = df_filtered['CREDIT_LIMIT'].mean()
util_pct = min((df_filtered['BALANCE'].sum() / df_filtered['CREDIT_LIMIT'].sum()) * 100, 100.0)
avail_credit = max(avg_limit - avg_balance, 0.0)
period_spend = df_filtered['PURCHASES'].mean() * period_scale
full_pay_rate = df_filtered['PRC_FULL_PAYMENT'].mean() * 100

util_status = "High Utilization Watch" if util_pct > 65 else "Healthy Exposure"

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        f'<div class="obsidian-card">'
        f'<div class="kpi-label">Credit Utilization</div>'
        f'<div class="kpi-value">{util_pct:.1f}<span class="gold-text">%</span></div>'
        f'<div class="progress-track"><div class="progress-fill" style="width: {util_pct:.1f}%;"></div></div>'
        f'<div class="kpi-sub">{util_status} ({len(df_filtered):,} accts)</div>'
        f'</div>',
        unsafe_allow_html=True
    )

with k2:
    st.markdown(
        f'<div class="obsidian-card">'
        f'<div class="kpi-label">Avg Statement Balance</div>'
        f'<div class="kpi-value">${avg_balance:,.2f}</div>'
        f'<div class="kpi-sub">Period Spend: <span class="gold-text">${period_spend:,.2f}</span> ({period_filter})</div>'
        f'</div>',
        unsafe_allow_html=True
    )

with k3:
    st.markdown(
        f'<div class="obsidian-card">'
        f'<div class="kpi-label">Available Credit</div>'
        f'<div class="kpi-value">${avail_credit:,.2f}</div>'
        f'<div class="kpi-sub">Mean Credit Limit: ${avg_limit:,.2f}</div>'
        f'</div>',
        unsafe_allow_html=True
    )

with k4:
    st.markdown(
        f'<div class="obsidian-card">'
        f'<div class="kpi-label">Full Payment Discipline</div>'
        f'<div class="kpi-value">{full_pay_rate:.1f}%</div>'
        f'<div class="kpi-sub">Next Billing Cutoff: <span style="color:#F5F2EB;">Dec 28, 2026</span></div>'
        f'</div>',
        unsafe_allow_html=True
    )

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 5. ROW 2 — SPLIT GRID (2:1)
#    KIRI: EXPENDITURE TREND & BEHAVIORAL MAP | KANAN: SPEND BREAKDOWN
# ==============================================================================
col_left, col_right = st.columns([2, 1])

with col_left:
    chart_tab1, chart_tab2 = st.tabs(["EXPENDITURE TREND (30D)", "RETAIL SPEND VS. CASH ADVANCE MAP"])

    with chart_tab1:
        days = pd.date_range(end="2026-12-10", periods=30, freq="D")
        base_daily = (df_filtered['PURCHASES'].mean() + df_filtered['CASH_ADVANCE'].mean()) / 30.0
        weekday_mult = np.array([0.85, 0.90, 0.95, 1.05, 1.25, 1.30, 0.70])
        daily_vals = [
            base_daily * weekday_mult[d.weekday()] * (0.88 + 0.24 * ((i * 7 + 3) % 11) / 10.0)
            for i, d in enumerate(days)
        ]

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=days.strftime("%b %d"),
            y=daily_vals,
            marker_color="#C9A24D",
            marker_line_width=0,
            hovertemplate="<b>%{x}</b><br>Avg Daily Volume: $%{y:,.2f}<extra></extra>"
        ))
        fig_trend.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=12, r=12, t=16, b=12),
            height=290,
            bargap=0.35,
            xaxis=dict(
                showgrid=False,
                tickfont=dict(color="#8C8578", size=11, family="Inter"),
                nticks=8,
                linecolor="#26231D"
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor="#1F1D18",
                gridwidth=1,
                zeroline=False,
                tickprefix="$",
                tickfont=dict(color="#8C8578", size=11, family="Inter")
            ),
            hoverlabel=dict(
                bgcolor="#141310",
                bordercolor="#4A3E24",
                font=dict(color="#F5F2EB", family="Inter", size=12)
            )
        )
        st.markdown('<div class="obsidian-card" style="padding: 12px 14px;">', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-header" style="padding: 4px 6px 0 6px;">'
            f'<span class="section-title">Daily Transaction Volume &middot; {period_filter}</span>'
            f'<span class="section-meta">30D Mean Volume: <strong style="color:#F5F2EB;">${sum(daily_vals):,.2f}</strong></span>'
            f'</div>',
            unsafe_allow_html=True
        )
        st.plotly_chart(fig_trend, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    with chart_tab2:
        # Scatter plot menggunakan sumbu finansial nyata (Total Purchases vs Cash Advance)
        seg_colors = ["#C9A24D", "#F5F2EB", "#8C7338", "#5C5343"]
        fig_map = go.Figure()
        for idx, c_id in enumerate(sorted(persona_map.keys())):
            sub = df_view[df_view['Cluster'] == c_id]
            # Sampling hingga 450 titik per segmen agar visual tajam dan responsif
            sub_plot = sub.sample(min(len(sub), 450), random_state=42)
            fig_map.add_trace(go.Scatter(
                x=sub_plot['PURCHASES'],
                y=sub_plot['CASH_ADVANCE'],
                mode='markers',
                name=persona_map[c_id]['name'],
                marker=dict(
                    size=5.5,
                    color=seg_colors[idx % len(seg_colors)],
                    opacity=0.78,
                    line=dict(width=0)
                ),
                customdata=sub_plot[['CUST_ID', 'CREDIT_LIMIT', 'BALANCE']],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (" + persona_map[c_id]['name'] + ")<br>"
                    "Retail Purchases: $%{x:,.2f}<br>"
                    "Cash Advance: $%{y:,.2f}<br>"
                    "Credit Limit: $%{customdata[1]:,.2f}<extra></extra>"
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
                font=dict(color="#8C8578", size=11)
            ),
            xaxis=dict(
                title="Total Retail Purchases ($)",
                title_font=dict(color="#8C8578", size=11),
                showgrid=True,
                gridcolor="#1F1D18",
                zerolinecolor="#26231D",
                tickprefix="$",
                tickfont=dict(color="#8C8578", size=10)
            ),
            yaxis=dict(
                title="Cash Advance Drawn ($)",
                title_font=dict(color="#8C8578", size=11),
                showgrid=True,
                gridcolor="#1F1D18",
                zerolinecolor="#26231D",
                tickprefix="$",
                tickfont=dict(color="#8C8578", size=10)
            ),
            hoverlabel=dict(
                bgcolor="#141310",
                bordercolor="#4A3E24",
                font=dict(color="#F5F2EB", family="Inter", size=12)
            )
        )
        st.markdown('<div class="obsidian-card" style="padding: 12px 14px;">', unsafe_allow_html=True)
        st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    cat_oneoff = df_filtered['ONEOFF_PURCHASES'].mean()
    cat_install = df_filtered['INSTALLMENTS_PURCHASES'].mean()
    cat_cash = df_filtered['CASH_ADVANCE'].mean()
    cat_minpay = df_filtered['MINIMUM_PAYMENTS'].mean()
    total_cat = max(cat_oneoff + cat_install + cat_cash + cat_minpay, 1.0)

    categories = [
        ("One-Off Retail Purchases", cat_oneoff, (cat_oneoff / total_cat) * 100),
        ("Installment Plans", cat_install, (cat_install / total_cat) * 100),
        ("Cash Advance Disbursement", cat_cash, (cat_cash / total_cat) * 100),
        ("Minimum Payment Obligations", cat_minpay, (cat_minpay / total_cat) * 100),
    ]

    rows_html = "".join([
        f'<div class="mercury-row">'
        f'<div class="mercury-top"><span class="mercury-name">{name}</span>'
        f'<span><span class="mercury-val">${val:,.2f}</span><span class="mercury-pct">{pct:.1f}%</span></span></div>'
        f'<div class="mercury-track"><div class="mercury-fill" style="width: {pct:.1f}%;"></div></div>'
        f'</div>'
        for name, val, pct in categories
    ])

    seg_summary_html = "".join([
        f'<div style="display:flex; justify-content:space-between; font-size:12px; padding:5px 0; border-top:1px solid #1F1D18;">'
        f'<span style="color:#8C8578;">{persona_map[c_id]["name"]}</span>'
        f'<span style="color:#F5F2EB; font-variant-numeric:tabular-nums;">{int((df_view["Cluster"] == c_id).sum()):,} '
        f'<span style="color:#8C8578;">({(df_view["Cluster"] == c_id).mean()*100:.1f}%)</span></span>'
        f'</div>'
        for c_id in sorted(persona_map.keys())
    ])

    card_right_html = (
        f'<div class="obsidian-card" style="height: 100%;">'
        f'<div class="section-header"><span class="section-title">Spend Breakdown</span><span class="section-meta">Mean / Account</span></div>'
        f'{rows_html}'
        f'<div style="margin-top: 18px; padding-top: 6px;">'
        f'<div class="section-title" style="margin-bottom: 6px;">Portfolio Segment Share</div>'
        f'{seg_summary_html}'
        f'</div></div>'
    )
    st.markdown(card_right_html, unsafe_allow_html=True)

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 6. ROW 3 — OPERATIONAL WORKSPACE TABS:
#    TAB 1: ACCOUNT DIRECTORY (SEARCH, RISK FLAGS & CSV EXPORT)
#    TAB 2: SEGMENT STRATEGY MATRIX
#    TAB 3: CUSTOMER CREDIT SCREENING (SINGLE & BATCH CSV)
# ==============================================================================
t_ledger, t_strategy, t_screen = st.tabs([
    "ACCOUNT DIRECTORY & EXPORT",
    "SEGMENT STRATEGY MATRIX",
    "CUSTOMER CREDIT SCREENING"
])

with t_ledger:
    s_col1, s_col2, s_col3 = st.columns([2, 1.2, 1])
    with s_col1:
        search_id = st.text_input(
            "Search Account",
            placeholder="Search by Account ID (e.g. C10001)...",
            label_visibility="collapsed"
        )
    with s_col2:
        risk_filter = st.selectbox(
            "Filter Status",
            ["All Risk Status", "High Risk Only", "Eligible for Limit Increase", "High Utilization (>70%)"],
            label_visibility="collapsed"
        )
    with s_col3:
        export_cols = ['CUST_ID', 'Segment_Name', 'Decision_Status', 'CREDIT_LIMIT', 'BALANCE', 'PURCHASES', 'CASH_ADVANCE', 'PRC_FULL_PAYMENT']
        csv_bytes = df_filtered[export_cols].to_csv(index=False).encode('utf-8')
        st.download_button(
            label=f"Export Segment CSV ({len(df_filtered):,})",
            data=csv_bytes,
            file_name=f"cardholders_{selected_segment.lower().replace(' ', '_')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    df_table = df_filtered.copy()
    if search_id.strip():
        df_table = df_table[df_table['CUST_ID'].str.contains(search_id.strip(), case=False, na=False)]
    if risk_filter == "High Risk Only":
        df_table = df_table[df_table['Segment_Name'] == "Cash Advance Seekers"]
    elif risk_filter == "Eligible for Limit Increase":
        df_table = df_table[df_table['Segment_Name'] == "Active Retail Spenders"]
    elif risk_filter == "High Utilization (>70%)":
        df_table = df_table[(df_table['BALANCE'] / df_table['CREDIT_LIMIT'].replace(0, np.nan)) > 0.70]

    sample_df = df_table.head(20)
    tbody_rows = ""
    for _, r in sample_df.iterrows():
        util_row = (r['BALANCE'] / r['CREDIT_LIMIT'] * 100) if r['CREDIT_LIMIT'] > 0 else 0
        seg = r['Segment_Name']
        if seg == "Cash Advance Seekers":
            badge_html = f'<span class="badge-risk">{seg}</span>'
        elif seg == "Active Retail Spenders":
            badge_html = f'<span class="badge-gold">{seg}</span>'
        else:
            badge_html = f'<span class="badge-neutral">{seg}</span>'

        tbody_rows += (
            f'<tr>'
            f'<td style="font-weight:500;">{r["CUST_ID"]}</td>'
            f'<td>{badge_html}</td>'
            f'<td style="color:#8C8578; font-size:12px;">{r["Decision_Status"]}</td>'
            f'<td class="num">${r["CREDIT_LIMIT"]:,.2f}</td>'
            f'<td class="num">${r["BALANCE"]:,.2f}</td>'
            f'<td class="num">{util_row:.1f}%</td>'
            f'<td class="num">${r["CASH_ADVANCE"]:,.2f}</td>'
            f'<td class="num" style="color:#C9A24D; font-weight:500;">${r["PURCHASES"]:,.2f}</td>'
            f'</tr>'
        )

    if not tbody_rows:
        tbody_rows = '<tr><td colspan="8" style="text-align:center; color:#8C8578; padding:24px;">No matching accounts found for the current filter.</td></tr>'

    table_ledger_html = (
        f'<div class="table-wrapper"><table class="obsidian-table"><thead><tr>'
        f'<th>Account ID</th><th>Behavioral Segment</th><th>Recommended Action</th>'
        f'<th class="num">Credit Limit</th><th class="num">Statement Balance</th>'
        f'<th class="num">Utilization</th><th class="num">Cash Advance</th><th class="num">Total Purchases</th>'
        f'</tr></thead><tbody>{tbody_rows}</tbody></table></div>'
    )
    st.markdown(table_ledger_html, unsafe_allow_html=True)

with t_strategy:
    prof_df = df_view.groupby('Cluster')[feature_cols].mean()
    prof_counts = df_view['Cluster'].value_counts()

    prof_rows = ""
    for c_id in sorted(persona_map.keys()):
        row = prof_df.loc[c_id]
        seg = persona_map[c_id]['name']
        dec = persona_map[c_id]['decision']
        badge_cls = "badge-risk" if seg == "Cash Advance Seekers" else ("badge-gold" if seg == "Active Retail Spenders" else "badge-neutral")
        prof_rows += (
            f'<tr>'
            f'<td><span class="{badge_cls}">{seg}</span></td>'
            f'<td style="color:#F5F2EB; font-size:12px;">{dec}</td>'
            f'<td class="num">{int(prof_counts[c_id]):,}</td>'
            f'<td class="num">${row["CREDIT_LIMIT"]:,.2f}</td>'
            f'<td class="num">${row["BALANCE"]:,.2f}</td>'
            f'<td class="num">${row["PURCHASES"]:,.2f}</td>'
            f'<td class="num">${row["CASH_ADVANCE"]:,.2f}</td>'
            f'<td class="num">{row["PRC_FULL_PAYMENT"]*100:.1f}%</td>'
            f'</tr>'
        )

    table_prof_html = (
        f'<div class="table-wrapper"><table class="obsidian-table"><thead><tr>'
        f'<th>Customer Persona</th><th>Credit Policy Action</th><th class="num">Accounts</th>'
        f'<th class="num">Avg Limit</th><th class="num">Avg Balance</th>'
        f'<th class="num">Avg Purchases</th><th class="num">Avg Cash Advance</th><th class="num">Full Pay %</th>'
        f'</tr></thead><tbody>{prof_rows}</tbody></table></div>'
    )
    st.markdown(table_prof_html, unsafe_allow_html=True)

with t_screen:
    st.markdown(
        '<div style="font-size:13px; color:#8C8578; margin-bottom:14px;">'
        'Evaluate existing cardholders after their initial 3–6 month usage period to determine credit limit eligibility or risk containment.'
        '</div>',
        unsafe_allow_html=True
    )

    scr_left, scr_right = st.columns([1.3, 1])

    with scr_left:
        st.markdown('<div class="obsidian-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="margin-bottom:12px;">Single Account Behavioral Assessment</div>', unsafe_allow_html=True)

        in1, in2, in3 = st.columns(3)
        with in1:
            in_limit = st.number_input("Credit Limit ($)", min_value=100.0, max_value=50000.0, value=5000.0, step=250.0)
            in_balance = st.number_input("Current Balance ($)", min_value=0.0, max_value=50000.0, value=1200.0, step=100.0)
        with in2:
            in_oneoff = st.number_input("One-Off Purchases ($)", min_value=0.0, max_value=50000.0, value=1800.0, step=100.0)
            in_install = st.number_input("Installment Purchases ($)", min_value=0.0, max_value=50000.0, value=900.0, step=100.0)
        with in3:
            in_cash = st.number_input("Cash Advance ($)", min_value=0.0, max_value=50000.0, value=0.0, step=100.0)
            in_fullpay = st.slider("Full Payment Ratio (%)", min_value=0, max_value=100, value=75)

        # Bangun vektor 17 fitur lengkap menggunakan median portofolio untuk fitur pendukung lainnya
        median_vec = df[feature_cols].median().to_dict()
        median_vec['CREDIT_LIMIT'] = in_limit
        median_vec['BALANCE'] = in_balance
        median_vec['ONEOFF_PURCHASES'] = in_oneoff
        median_vec['INSTALLMENTS_PURCHASES'] = in_install
        median_vec['PURCHASES'] = in_oneoff + in_install
        median_vec['CASH_ADVANCE'] = in_cash
        median_vec['PRC_FULL_PAYMENT'] = in_fullpay / 100.0
        median_vec['PURCHASES_FREQUENCY'] = 0.85 if (in_oneoff + in_install) > 500 else 0.15
        median_vec['ONEOFF_PURCHASES_FREQUENCY'] = 0.50 if in_oneoff > 200 else 0.05
        median_vec['PURCHASES_INSTALLMENTS_FREQUENCY'] = 0.50 if in_install > 200 else 0.05
        median_vec['CASH_ADVANCE_FREQUENCY'] = 0.45 if in_cash > 300 else 0.0

        input_df = pd.DataFrame([median_vec])[feature_cols]
        for col in skewed_cols:
            input_df[col] = np.log1p(input_df[col])
        input_scaled = scaler.transform(input_df)
        pred_cluster = int(model.predict(input_scaled)[0])
        pred_info = persona_map[pred_cluster]

        st.markdown('</div>', unsafe_allow_html=True)

    with scr_right:
        util_sim = (in_balance / in_limit * 100) if in_limit > 0 else 0
        st.markdown(
            f'<div class="advisory-box" style="height: 100%; margin-bottom:0;">'
            f'<div class="advisory-tag">SCREENING RESULT &middot; {pred_info["tag"]}</div>'
            f'<div class="advisory-title">{pred_info["name"]}</div>'
            f'<div style="font-size:13px; color:#C9A24D; font-weight:500; margin-bottom:8px;">Policy Decision: {pred_info["decision"]}</div>'
            f'<div class="advisory-desc" style="margin-bottom:12px;">{pred_info["action"]}</div>'
            f'<div style="border-top:1px solid #26231D; padding-top:10px; font-size:12px; color:#8C8578; display:flex; justify-content:space-between;">'
            f'<span>Simulated Utilization: <strong style="color:#F5F2EB;">{util_sim:.1f}%</strong></span>'
            f'<span>Total Purchases: <strong style="color:#F5F2EB;">${(in_oneoff+in_install):,.2f}</strong></span>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Batch Upload CSV/Excel untuk evaluasi banyak nasabah baru sekaligus
    st.markdown('<div class="obsidian-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title" style="margin-bottom:8px;">Batch Portfolio Screening (Upload CSV / Excel)</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload new cardholder dataset containing the 17 behavioral columns",
        type=["csv", "xlsx"],
        label_visibility="collapsed"
    )
    if uploaded_file is not None:
        try:
            new_df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
            missing_cols = [c for c in feature_cols if c not in new_df.columns]
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
            else:
                proc_new = new_df[feature_cols].fillna(df[feature_cols].median()).copy()
                for col in skewed_cols:
                    proc_new[col] = np.log1p(proc_new[col].clip(lower=0))
                scaled_new = scaler.transform(proc_new)
                preds = model.predict(scaled_new)
                new_df['Assigned_Segment'] = [persona_map[c]['name'] for c in preds]
                new_df['Credit_Policy_Decision'] = [persona_map[c]['decision'] for c in preds]

                st.success(f"Successfully screened {len(new_df):,} accounts.")
                out_csv = new_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Screened Results (.csv)",
                    data=out_csv,
                    file_name="screened_cardholders_result.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Unable to process file: {e}")
    st.markdown('</div>', unsafe_allow_html=True)
