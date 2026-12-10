import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# ==============================================================================
# 1. KONFIGURASI HALAMAN & SISTEM DESAIN (OBSIDIAN & BRUSHED GOLD)
# ==============================================================================
st.set_page_config(
    page_title="Credit Card Usage & Segmentation",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

    /* Global Canvas & Typography */
    html, body, [class*="css"], .stApp {
        background-color: #0C0B09 !important;
        color: #F5F2EB !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        font-variant-numeric: tabular-nums !important;
    }

    /* Hide default Streamlit chrome for clean Linear/Vercel look */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1360px !important;
    }

    /* Hairline Divider */
    hr {
        border: none !important;
        border-top: 1px solid #26231D !important;
        margin: 1.25rem 0 !important;
    }

    /* Card Surface (Flat, 1px hairline border, no shadow/glow) */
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

    /* Progress Bar (KPI Utilization & Mercury Category Breakdown) */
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

    /* Section Title inside Cards */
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

    /* Mercury-style Horizontal Breakdown Rows */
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

    /* Clean HTML Table (Linear / Vercel style) */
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

    /* Streamlit Widget Overrides (Selectbox, Radio, Number Input) */
    div[data-baseweb="select"] > div {
        background-color: #141310 !important;
        border: 1px solid #26231D !important;
        border-radius: 6px !important;
        color: #F5F2EB !important;
        font-size: 13px !important;
    }
    div[data-baseweb="select"] > div:hover {
        border-color: #4A3E24 !important;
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
    /* Hide radio circle dot for segmented pill look */
    div[role="radiogroup"] label > div:first-child {
        display: none !important;
    }

    /* Tabs styling */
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
# 2. LOAD DATA & CLUSTERING PIPELINE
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

@st.cache_data
def run_clustering(df_in, algo_name, k):
    df_proc = df_in[feature_cols].copy()
    for col in skewed_cols:
        df_proc[col] = np.log1p(df_proc[col])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_proc)

    if algo_name == "K-Means":
        model = KMeans(n_clusters=k, init='k-means++', n_init=15, random_state=42)
    else:
        model = AgglomerativeClustering(n_clusters=k, linkage='ward')

    labels = model.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    dbi = davies_bouldin_score(X_scaled, labels)
    chi = calinski_harabasz_score(X_scaled, labels)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    return labels, X_scaled, scaler, model, (sil, dbi, chi), coords, pca.explained_variance_ratio_

# ==============================================================================
# 3. HEADER BAR (JUDUL, SEGMENTED FILTER, & DROPDOWN MODEL/KARTU)
# ==============================================================================
h_left, h_mid, h_right = st.columns([2.2, 1.5, 1.6])

with h_left:
    st.markdown("""
        <div style="padding-top: 2px;">
            <div style="font-size: 18px; font-weight: 600; color: #F5F2EB; letter-spacing: -0.01em;">
                Credit Card Usage
            </div>
            <div style="font-size: 12px; color: #8C8578; margin-top: 2px;">
                Portfolio Segmentation &amp; Behavioral Telemetry &middot; 8,950 Accounts
            </div>
        </div>
    """, unsafe_allow_html=True)

with h_mid:
    period_filter = st.radio(
        "Periode",
        ["7D", "30D", "Billing Cycle", "YTD"],
        index=1,
        horizontal=True,
        label_visibility="collapsed"
    )

with h_right:
    c_algo, c_k = st.columns([1.4, 0.8])
    with c_algo:
        algo_choice = st.selectbox(
            "Model",
            ["K-Means", "Hierarchical Ward"],
            label_visibility="collapsed"
        )
    with c_k:
        k_val = st.selectbox(
            "k",
            [2, 3, 4, 5, 6],
            index=2,
            format_func=lambda x: f"k = {x}",
            label_visibility="collapsed"
        )

st.markdown("<hr>", unsafe_allow_html=True)

# Jalankan Model
labels, X_scaled, scaler, model, (sil, dbi, chi), coords, var_ratio = run_clustering(df, algo_choice, k_val)
df_view = df.copy()
df_view['Cluster'] = labels
df_view['PC1'] = coords[:, 0]
df_view['PC2'] = coords[:, 1]

# Filter Segmen / Kartu (All Portfolio atau per Cluster)
cluster_options = ["All Accounts (Portfolio)"] + [f"Segment 0{i} · Cluster {i}" for i in range(k_val)]
f_col1, f_col2 = st.columns([1.4, 3.6])
with f_col1:
    selected_segment = st.selectbox(
        "Account Tier",
        cluster_options,
        label_visibility="collapsed"
    )
with f_col2:
    st.markdown(f"""
        <div style="display:flex; justify-content:flex-end; align-items:center; height:38px; gap:16px; font-size:12px; color:#8C8578;">
            <span>SILHOUETTE <strong style="color:#C9A24D;">{sil:.4f}</strong></span>
            <span>&middot;</span>
            <span>DAVIES-BOULDIN <strong style="color:#F5F2EB;">{dbi:.4f}</strong></span>
            <span>&middot;</span>
            <span>CALINSKI-HARABASZ <strong style="color:#F5F2EB;">{chi:,.1f}</strong></span>
        </div>
    """, unsafe_allow_html=True)

if selected_segment != "All Accounts (Portfolio)":
    seg_idx = int(selected_segment.split("Cluster ")[1])
    df_filtered = df_view[df_view['Cluster'] == seg_idx].copy()
else:
    df_filtered = df_view.copy()

# Skala faktor periode untuk simulasi tampilan metrik & tren
period_scale = {"7D": 0.25, "30D": 1.0, "Billing Cycle": 1.0, "YTD": 12.0}[period_filter]

# ==============================================================================
# 4. ROW 1 — 4 KPI CARDS (OBSIDIAN & SATIN GOLD)
# ==============================================================================
avg_balance = df_filtered['BALANCE'].mean() * (0.3 if period_filter == "7D" else 1.0)
avg_limit = df_filtered['CREDIT_LIMIT'].mean()
util_pct = min((df_filtered['BALANCE'].sum() / df_filtered['CREDIT_LIMIT'].sum()) * 100, 100.0)
avail_credit = max(avg_limit - avg_balance, 0.0)
period_spend = df_filtered['PURCHASES'].mean() * period_scale
full_pay_rate = df_filtered['PRC_FULL_PAYMENT'].mean() * 100

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
        <div class="obsidian-card">
            <div class="kpi-label">Credit Utilization</div>
            <div class="kpi-value">{util_pct:.1f}<span class="gold-text">%</span></div>
            <div class="progress-track">
                <div class="progress-fill" style="width: {util_pct:.1f}%;"></div>
            </div>
            <div class="kpi-sub">Avg Balance / Limit ({len(df_filtered):,} accts)</div>
        </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
        <div class="obsidian-card">
            <div class="kpi-label">Current Statement Balance</div>
            <div class="kpi-value">${avg_balance:,.2f}</div>
            <div class="kpi-sub">Period Spend: <span class="gold-text">${period_spend:,.2f}</span> ({period_filter})</div>
        </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
        <div class="obsidian-card">
            <div class="kpi-label">Available Credit</div>
            <div class="kpi-value">${avail_credit:,.2f}</div>
            <div class="kpi-sub">Mean Credit Limit: ${avg_limit:,.2f}</div>
        </div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
        <div class="obsidian-card">
            <div class="kpi-label">Full Payment Ratio</div>
            <div class="kpi-value">{full_pay_rate:.1f}%</div>
            <div class="kpi-sub">Next Cycle Close: <span style="color:#F5F2EB;">Dec 28, 2026</span></div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 5. ROW 2 — SPLIT GRID (2:1)
#    KIRI: MONOCHROMATIC BAR/LINE CHART | KANAN: MERCURY HORIZONTAL BARS
# ==============================================================================
col_left, col_right = st.columns([2, 1])

with col_left:
    chart_tab1, chart_tab2 = st.tabs(["EXPENDITURE TREND (30D)", "CLUSTER PROJECTION (PCA 2D)"])

    with chart_tab1:
        # Bangun seri 30-hari deterministik berbasis profil transaksi segmen terpilih
        np.random.seed(42)
        days = pd.date_range(end="2026-12-10", periods=30, freq="D")
        base_daily = (df_filtered['PURCHASES'].mean() + df_filtered['CASH_ADVANCE'].mean()) / 30.0
        # Pola ritme belanja mingguan yang realistis (akhir pekan sedikit lebih tinggi)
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
            hovertemplate="<b>%{x}</b><br>Spend: $%{y:,.2f}<extra></extra>"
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
                tickangle=0,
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
        st.markdown(f"""
            <div class="section-header" style="padding: 4px 6px 0 6px;">
                <span class="section-title">Daily Transaction Volume &middot; {period_filter}</span>
                <span class="section-meta">Total Mean: <strong style="color:#F5F2EB;">${sum(daily_vals):,.2f}</strong></span>
            </div>
        """, unsafe_allow_html=True)
        st.plotly_chart(fig_trend, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    with chart_tab2:
        # Monochromatic Gold-to-Obsidian palette untuk scatter PCA
        gold_shades = ["#C9A24D", "#8C7338", "#F5F2EB", "#5C5343", "#A68942", "#6E6556"]
        fig_pca = go.Figure()
        for c_id in range(k_val):
            sub = df_view[df_view['Cluster'] == c_id]
            fig_pca.add_trace(go.Scatter(
                x=sub['PC1'],
                y=sub['PC2'],
                mode='markers',
                name=f"Cluster {c_id}",
                marker=dict(
                    size=5,
                    color=gold_shades[c_id % len(gold_shades)],
                    opacity=0.75,
                    line=dict(width=0)
                ),
                customdata=sub[['CUST_ID', 'BALANCE', 'PURCHASES']],
                hovertemplate="<b>%{customdata[0]}</b> (Cluster " + str(c_id) + ")<br>Balance: $%{customdata[1]:,.2f}<br>Purchases: $%{customdata[2]:,.2f}<extra></extra>"
            ))
        fig_pca.update_layout(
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
                title=f"PC1 ({var_ratio[0]*100:.1f}%)",
                title_font=dict(color="#8C8578", size=11),
                showgrid=True,
                gridcolor="#1F1D18",
                zerolinecolor="#26231D",
                tickfont=dict(color="#8C8578", size=10)
            ),
            yaxis=dict(
                title=f"PC2 ({var_ratio[1]*100:.1f}%)",
                title_font=dict(color="#8C8578", size=11),
                showgrid=True,
                gridcolor="#1F1D18",
                zerolinecolor="#26231D",
                tickfont=dict(color="#8C8578", size=10)
            )
        )
        st.markdown('<div class="obsidian-card" style="padding: 12px 14px;">', unsafe_allow_html=True)
        st.plotly_chart(fig_pca, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    # Mercury-style Breakdown Kategori Pengeluaran (Horizontal Bars, angka rata kanan)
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

    rows_html = ""
    for name, val, pct in categories:
        rows_html += f"""
            <div class="mercury-row">
                <div class="mercury-top">
                    <span class="mercury-name">{name}</span>
                    <span>
                        <span class="mercury-val">${val:,.2f}</span>
                        <span class="mercury-pct">{pct:.1f}%</span>
                    </span>
                </div>
                <div class="mercury-track">
                    <div class="mercury-fill" style="width: {pct:.1f}%;"></div>
                </div>
            </div>
        """

    # Ringkasan proporsi populasi antar klaster di bagian bawah kartu kanan
    seg_summary_html = ""
    for c_id in range(k_val):
        cnt = int((df_view['Cluster'] == c_id).sum())
        c_pct = (cnt / len(df_view)) * 100
        seg_summary_html += f"""
            <div style="display:flex; justify-content:space-between; font-size:12px; padding:4px 0; border-top:1px solid #1F1D18;">
                <span style="color:#8C8578;">Cluster {c_id} ({algo_choice})</span>
                <span style="color:#F5F2EB; font-variant-numeric:tabular-nums;">{cnt:,} <span style="color:#8C8578;">({c_pct:.1f}%)</span></span>
            </div>
        """

    st.markdown(f"""
        <div class="obsidian-card" style="height: 100%;">
            <div class="section-header">
                <span class="section-title">Spend Breakdown</span>
                <span class="section-meta">Mean / Account</span>
            </div>
            {rows_html}
            <div style="margin-top: 18px; padding-top: 6px;">
                <div class="section-title" style="margin-bottom: 6px;">Cluster Distribution</div>
                {seg_summary_html}
            </div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 6. ROW 3 — RECENT ACCOUNT LEDGER & CLUSTER PROFILING TABLE
# ==============================================================================
t_ledger, t_profile = st.tabs(["ACCOUNT TELEMETRY LEDGER", "CLUSTER CENTROID PROFILE"])

with t_ledger:
    sample_df = df_filtered.head(15)
    tbody_rows = ""
    for _, r in sample_df.iterrows():
        util_row = (r['BALANCE'] / r['CREDIT_LIMIT'] * 100) if r['CREDIT_LIMIT'] > 0 else 0
        tbody_rows += f"""
            <tr>
                <td style="font-weight:500;">{r['CUST_ID']}</td>
                <td><span class="badge-gold">Cluster {int(r['Cluster'])}</span></td>
                <td class="num">${r['CREDIT_LIMIT']:,.2f}</td>
                <td class="num">${r['BALANCE']:,.2f}</td>
                <td class="num" style="color:#8C8578;">{util_row:.1f}%</td>
                <td class="num">${r['CASH_ADVANCE']:,.2f}</td>
                <td class="num" style="color:#C9A24D; font-weight:500;">${r['PURCHASES']:,.2f}</td>
            </tr>
        """

    st.markdown(f"""
        <div class="table-wrapper">
            <table class="obsidian-table">
                <thead>
                    <tr>
                        <th>Account ID</th>
                        <th>Assigned Segment</th>
                        <th class="num">Credit Limit</th>
                        <th class="num">Statement Balance</th>
                        <th class="num">Utilization</th>
                        <th class="num">Cash Advance</th>
                        <th class="num">Total Purchases</th>
                    </tr>
                </thead>
                <tbody>
                    {tbody_rows}
                </tbody>
            </table>
        </div>
    """, unsafe_allow_html=True)

with t_profile:
    prof_df = df_view.groupby('Cluster')[feature_cols].mean()
    prof_counts = df_view['Cluster'].value_counts()

    prof_rows = ""
    for c_id in range(k_val):
        row = prof_df.loc[c_id]
        prof_rows += f"""
            <tr>
                <td><span class="badge-gold">Cluster {c_id}</span></td>
                <td class="num">{int(prof_counts[c_id]):,}</td>
                <td class="num">${row['BALANCE']:,.2f}</td>
                <td class="num">${row['PURCHASES']:,.2f}</td>
                <td class="num">${row['ONEOFF_PURCHASES']:,.2f}</td>
                <td class="num">${row['INSTALLMENTS_PURCHASES']:,.2f}</td>
                <td class="num">${row['CASH_ADVANCE']:,.2f}</td>
                <td class="num">${row['CREDIT_LIMIT']:,.2f}</td>
                <td class="num">{row['PRC_FULL_PAYMENT']*100:.1f}%</td>
            </tr>
        """

    st.markdown(f"""
        <div class="table-wrapper">
            <table class="obsidian-table">
                <thead>
                    <tr>
                        <th>Segment</th>
                        <th class="num">Accounts</th>
                        <th class="num">Avg Balance</th>
                        <th class="num">Avg Purchases</th>
                        <th class="num">One-Off</th>
                        <th class="num">Installments</th>
                        <th class="num">Cash Advance</th>
                        <th class="num">Credit Limit</th>
                        <th class="num">Full Pay %</th>
                    </tr>
                </thead>
                <tbody>
                    {prof_rows}
                </tbody>
            </table>
        </div>
    """, unsafe_allow_html=True)
