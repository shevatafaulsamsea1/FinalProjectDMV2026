import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

st.set_page_config(page_title="Segmentasi Nasabah Kartu Kredit", layout="wide")

st.title("Dashboard Segmentasi Nasabah Kartu Kredit")
st.markdown("Aplikasi interaktif analisis *clustering* menggunakan metode **K-Means** dan **Agglomerative Hierarchical Clustering**.")

@st.cache_data
def load_data():
    df = pd.read_excel("CC_GENERAL_Clean_Clustered.xlsx")
    return df

df = load_data()
feature_cols = [c for c in df.columns if c not in ['CUST_ID', 'Cluster_KMeans', 'Cluster_Hierarchical']]

# Sidebar Kontrol
st.sidebar.header("Pengaturan Model")
algo = st.sidebar.selectbox("Pilih Algoritma Clustering:", ["K-Means", "Agglomerative Hierarchical (Ward)"])
k_clusters = st.sidebar.slider("Jumlah Klaster (k):", min_value=2, max_value=7, value=4)

# Preprocessing & Pemodelan Dinamis
skewed_cols = [
    'BALANCE', 'PURCHASES', 'ONEOFF_PURCHASES', 'INSTALLMENTS_PURCHASES',
    'CASH_ADVANCE', 'CASH_ADVANCE_TRX', 'PURCHASES_TRX', 'CREDIT_LIMIT',
    'PAYMENTS', 'MINIMUM_PAYMENTS'
]
df_proc = df[feature_cols].copy()
for col in skewed_cols:
    df_proc[col] = np.log1p(df_proc[col])

X_scaled = StandardScaler().fit_transform(df_proc)

if algo == "K-Means":
    model = KMeans(n_clusters=k_clusters, init='k-means++', n_init=10, random_state=42)
else:
    model = AgglomerativeClustering(n_clusters=k_clusters, linkage='ward')

labels = model.fit_predict(X_scaled)
df['Selected_Cluster'] = labels.astype(str)

# Metrik Evaluasi
sil = silhouette_score(X_scaled, labels)
dbi = davies_bouldin_score(X_scaled, labels)

col1, col2, col3 = st.columns(3)
col1.metric("Total Nasabah", f"{len(df):,}")
col2.metric("Silhouette Score", f"{sil:.4f}")
col3.metric("Davies-Bouldin Index", f"{dbi:.4f}")

# Visualisasi PCA 2D Interaktif
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
df['PC1'] = coords[:, 0]
df['PC2'] = coords[:, 1]

st.subheader(f"Visualisasi Sebaran Klaster ({algo}, k={k_clusters})")
fig_pca = px.scatter(
    df, x='PC1', y='PC2', color='Selected_Cluster',
    hover_data=['CUST_ID', 'BALANCE', 'PURCHASES', 'CASH_ADVANCE', 'CREDIT_LIMIT'],
    title="Proyeksi Principal Component Analysis (PCA 2D)"
)
st.plotly_chart(fig_pca, use_container_width=True)

# Tabel Profiling Klaster
st.subheader("Profil Rata-Rata Karakteristik Setiap Klaster")
profile = df.groupby('Selected_Cluster')[feature_cols].mean().round(2)
profile['Jumlah_Nasabah'] = df['Selected_Cluster'].value_counts()
st.dataframe(profile, use_container_width=True)
