import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# ==============================================================================
# KONFIGURASI HALAMAN & CUSTOM CSS
# ==============================================================================
st.set_page_config(
    page_title="Credit Card Customer Segmentation",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(30, 58, 138, 0.2);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: white;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        opacity: 0.9;
    }
    div[data-testid="metric-container"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #2563eb;
        padding: 1rem 1.2rem;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
</style>
""", unsafe_allow_html=True)

# Header Banner
st.markdown("""
<div class="main-header">
    <h1>💳 Dashboard Segmentasi Nasabah Kartu Kredit</h1>
    <p>Analisis Unsupervised Learning menggunakan K-Means & Agglomerative Hierarchical Clustering</p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# LOAD & PREPROCESSING DATA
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
def preprocess_and_model(df_input, algo_name, k):
    df_proc = df_input[feature_cols].copy()
    for col in skewed_cols:
        df_proc[col] = np.log1p(df_proc[col])
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_proc)
    
    if algo_name == "K-Means":
        model = KMeans(n_clusters=k, init='k-means++', n_init=15, random_state=42)
    else:
        model = AgglomerativeClustering(n_clusters=k, linkage='ward')
        
    labels = model.fit_predict(X_scaled)
    
    # Evaluasi Metrik
    sil = silhouette_score(X_scaled, labels)
    dbi = davies_bouldin_score(X_scaled, labels)
    chi = calinski_harabasz_score(X_scaled, labels)
    
    # PCA 3D
    pca = PCA(n_components=3, random_state=42)
    coords = pca.fit_transform(X_scaled)
    var_ratio = pca.explained_variance_ratio_
    
    return labels, X_scaled, scaler, model, (sil, dbi, chi), coords, var_ratio

# ==============================================================================
# SIDEBAR PENGATURAN
# ==============================================================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/633/633611.png", width=65)
    st.title("Panel Kontrol Model")
    st.markdown("Sesuaikan algoritma dan parameter klasterisasi secara *real-time*.")
    
    algo = st.selectbox(
        "🧠 Algoritma Clustering:",
        ["K-Means", "Agglomerative Hierarchical (Ward)"]
    )
    k_clusters = st.slider(
        "🎯 Jumlah Klaster (k):",
        min_value=2, max_value=7, value=4
    )
    
    st.divider()
    st.info(
        "**Info Dataset:**\n"
        f"- Jumlah Nasabah: **{len(df):,}**\n"
        f"- Jumlah Fitur: **{len(feature_cols)} variabel**\n"
        "- Transformasi: `log1p` + `StandardScaler`"
    )

# Jalankan Model
labels, X_scaled, scaler, model, metrics, coords, var_ratio = preprocess_and_model(df, algo, k_clusters)
sil, dbi, chi = metrics

df_res = df.copy()
df_res['Klaster'] = [f"Klaster {i}" for i in labels]
df_res['PC1'] = coords[:, 0]
df_res['PC2'] = coords[:, 1]
df_res['PC3'] = coords[:, 2]

# ==============================================================================
# KPI METRICS ROW
# ==============================================================================
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Nasabah", f"{len(df_res):,}", "Data Bersih")
c2.metric("Silhouette Score", f"{sil:.4f}", "Semakin tinggi semakin baik")
c3.metric("Davies-Bouldin Index", f"{dbi:.4f}", "Semakin rendah semakin baik")
c4.metric("Calinski-Harabasz", f"{chi:,.1f}", "Separasi antar klaster")

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# TABS NAVIGASI UTAMA
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Ringkasan & Distribusi",
    "🌐 Proyeksi Klaster (2D & 3D)",
    "🎯 Profil & Radar Segmen",
    "🔮 Simulasi Prediksi Nasabah"
])

# --- TAB 1: RINGKASAN & DISTRIBUSI ---
with tab1:
    col_left, col_right = st.columns([1.2, 1])
    
    with col_left:
        st.subheader("Proporsi Jumlah Nasabah per Klaster")
        counts = df_res['Klaster'].value_counts().reset_index()
        counts.columns = ['Klaster', 'Jumlah Nasabah']
        counts['Persentase (%)'] = (counts['Jumlah Nasabah'] / len(df_res) * 100).round(2)
        
        fig_bar = px.bar(
            counts.sort_values('Klaster'),
            x='Klaster', y='Jumlah Nasabah',
            color='Klaster', text='Persentase (%)',
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig_bar.update_traces(texttemplate='%{text}%', textposition='outside')
        fig_bar.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig_bar, use_container_width=True)
        
    with col_right:
        st.subheader("Perbandingan Boxplot Variabel Utama")
        selected_var = st.selectbox(
            "Pilih Variabel untuk Dibandingkan:",
            ['BALANCE', 'PURCHASES', 'ONEOFF_PURCHASES', 'INSTALLMENTS_PURCHASES', 'CASH_ADVANCE', 'CREDIT_LIMIT', 'PAYMENTS', 'PRC_FULL_PAYMENT']
        )
        fig_box = px.box(
            df_res.sort_values('Klaster'),
            x='Klaster', y=selected_var, color='Klaster',
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig_box.update_layout(showlegend=False, height=345)
        st.plotly_chart(fig_box, use_container_width=True)

    st.subheader("Eksplorasi Data Hasil Klasterisasi")
    filter_cluster = st.multiselect(
        "Filter berdasarkan Klaster:",
        options=sorted(df_res['Klaster'].unique()),
        default=sorted(df_res['Klaster'].unique())
    )
    st.dataframe(
        df_res[df_res['Klaster'].isin(filter_cluster)].drop(columns=['Cluster_KMeans', 'Cluster_Hierarchical', 'PC1', 'PC2', 'PC3']).head(100),
        use_container_width=True
    )

# --- TAB 2: PROYEKSI KLASTER 2D & 3D ---
with tab2:
    st.subheader(f"Visualisasi Pemisahan Klaster ({algo}, k={k_clusters})")
    view_mode = st.radio("Mode Tampilan PCA:", ["2D Scatter Plot", "3D Interactive Scatter Plot"], horizontal=True)
    
    if view_mode == "2D Scatter Plot":
        fig_pca = px.scatter(
            df_res.sort_values('Klaster'),
            x='PC1', y='PC2', color='Klaster',
            hover_data=['CUST_ID', 'BALANCE', 'PURCHASES', 'CASH_ADVANCE', 'CREDIT_LIMIT'],
            color_discrete_sequence=px.colors.qualitative.Bold,
            labels={
                'PC1': f'PC1 ({var_ratio[0]*100:.1f}% Varians)',
                'PC2': f'PC2 ({var_ratio[1]*100:.1f}% Varians)'
            },
            height=550
        )
        fig_pca.update_traces(marker=dict(size=6, opacity=0.75))
        st.plotly_chart(fig_pca, use_container_width=True)
    else:
        fig_3d = px.scatter_3d(
            df_res.sort_values('Klaster'),
            x='PC1', y='PC2', z='PC3', color='Klaster',
            hover_data=['CUST_ID', 'BALANCE', 'PURCHASES', 'CASH_ADVANCE'],
            color_discrete_sequence=px.colors.qualitative.Bold,
            labels={
                'PC1': f'PC1 ({var_ratio[0]*100:.1f}%)',
                'PC2': f'PC2 ({var_ratio[1]*100:.1f}%)',
                'PC3': f'PC3 ({var_ratio[2]*100:.1f}%)'
            },
            height=620
        )
        fig_3d.update_traces(marker=dict(size=3.5, opacity=0.75))
        st.plotly_chart(fig_3d, use_container_width=True)

# --- TAB 3: PROFIL & RADAR CHART ---
with tab3:
    st.subheader("Karakteristik Rata-Rata Setiap Segmen Nasabah")
    
    profile_mean = df_res.groupby('Klaster')[feature_cols].mean().round(2)
    profile_mean.insert(0, 'Jumlah Nasabah', df_res['Klaster'].value_counts())
    
    # Tabel dengan gradient warna agar angka menonjol mudah dibaca
    st.dataframe(
        profile_mean.style.background_gradient(cmap="Blues", subset=feature_cols).format("{:,.2f}"),
        use_container_width=True
    )
    
    st.markdown("---")
    st.subheader("Radar Chart Perbandingan Perilaku Transaksi (Skala Ternormalisasi 0–1)")
    radar_vars = [
        'BALANCE', 'PURCHASES', 'ONEOFF_PURCHASES', 'INSTALLMENTS_PURCHASES',
        'CASH_ADVANCE', 'CREDIT_LIMIT', 'PAYMENTS', 'PRC_FULL_PAYMENT'
    ]
    
    norm_profile = pd.DataFrame(
        MinMaxScaler().fit_transform(profile_mean[radar_vars]),
        columns=radar_vars,
        index=profile_mean.index
    )
    
    fig_radar = go.Figure()
    colors = px.colors.qualitative.Bold
    for idx, cluster_name in enumerate(norm_profile.index):
        fig_radar.add_trace(go.Scatterpolar(
            r=norm_profile.loc[cluster_name].values,
            theta=radar_vars,
            fill='toself',
            name=cluster_name,
            line_color=colors[idx % len(colors)]
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        height=500
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# --- TAB 4: SIMULASI PREDIKSI NASABAH BARU ---
with tab4:
    st.subheader("Simulasi Segmentasi Nasabah Baru")
    if algo != "K-Means":
        st.warning("Fitur simulasi prediksi *real-time* hanya tersedia untuk algoritma **K-Means** (karena memiliki titik pusat/centroid). Silakan pilih **K-Means** di panel kiri untuk mencoba fitur ini.")
    else:
        st.markdown("Masukkan profil finansial nasabah baru di bawah ini untuk memprediksi masuk ke klaster mana:")
        
        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            in_balance = st.number_input("Saldo Kartu (BALANCE)", 0.0, 20000.0, 1500.0, step=100.0)
            in_purchases = st.number_input("Total Pembelian (PURCHASES)", 0.0, 50000.0, 1000.0, step=100.0)
            in_oneoff = st.number_input("Pembelian Sekali Bayar (ONEOFF)", 0.0, 40000.0, 600.0, step=100.0)
            in_install = st.number_input("Pembelian Cicilan (INSTALLMENTS)", 0.0, 25000.0, 400.0, step=100.0)
        with col_in2:
            in_cash_adv = st.number_input("Tarik Tunai (CASH_ADVANCE)", 0.0, 50000.0, 0.0, step=100.0)
            in_credit = st.number_input("Limit Kredit (CREDIT_LIMIT)", 50.0, 30000.0, 4500.0, step=250.0)
            in_payments = st.number_input("Total Pembayaran (PAYMENTS)", 0.0, 50000.0, 1500.0, step=100.0)
            in_min_pay = st.number_input("Pembayaran Minimum (MIN_PAYMENTS)", 0.0, 30000.0, 500.0, step=50.0)
        with col_in3:
            in_purch_freq = st.slider("Frekuensi Pembelian (0 - 1)", 0.0, 1.0, 0.5)
            in_cash_freq = st.slider("Frekuensi Tarik Tunai (0 - 1)", 0.0, 1.0, 0.0)
            in_full_pay = st.slider("Rasio Bayar Penuh (PRC_FULL_PAYMENT)", 0.0, 1.0, 0.2)
            in_tenure = st.slider("Masa Kepemilikan Kartu (TENURE Bulan)", 6, 12, 12)
            
        if st.button("🔍 Prediksi Segmen Nasabah", type="primary"):
            # Susun vector input sesuai urutan feature_cols
            input_dict = {col: df[col].median() for col in feature_cols}
            input_dict.update({
                'BALANCE': in_balance,
                'PURCHASES': in_purchases,
                'ONEOFF_PURCHASES': in_oneoff,
                'INSTALLMENTS_PURCHASES': in_install,
                'CASH_ADVANCE': in_cash_adv,
                'PURCHASES_FREQUENCY': in_purch_freq,
                'CASH_ADVANCE_FREQUENCY': in_cash_freq,
                'CREDIT_LIMIT': in_credit,
                'PAYMENTS': in_payments,
                'MINIMUM_PAYMENTS': in_min_pay,
                'PRC_FULL_PAYMENT': in_full_pay,
                'TENURE': in_tenure
            })
            
            df_new = pd.DataFrame([input_dict])[feature_cols]
            for col in skewed_cols:
                df_new[col] = np.log1p(df_new[col])
            
            X_new_scaled = scaler.transform(df_new)
            pred_cluster = model.predict(X_new_scaled)[0]
            
            st.success(f"Hasil Prediksi: Nasabah ini termasuk dalam **Klaster {pred_cluster}**!")
