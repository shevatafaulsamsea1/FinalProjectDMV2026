import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timezone, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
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
