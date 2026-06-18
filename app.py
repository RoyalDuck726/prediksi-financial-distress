"""
=============================================================================
PREDIKSI KESULITAN KEUANGAN PERUSAHAAN PROPERTI INDONESIA
Menggunakan Model Altman Z"-Score (Emerging Market) + MDA Baru + Random Forest
=============================================================================
Rumus Altman Original:
  Z" = 6.56*X1 + 3.26*X2 + 6.72*X3 + 1.05*X4

Rumus MDA Baru (diturunkan dari data):
  Z_MDA = a*X1 + b*X2 + c*X3 + d*X4
  (koefisien a,b,c,d diperoleh dari Linear Discriminant Analysis)

  X1 = Working Capital / Total Assets
  X2 = Retained Earnings / Total Assets
  X3 = EBIT / Total Assets
  X4 = Book Value of Equity / Total Liabilities

Cutoff Altman:
  Z" > 2.60  → Safe Zone (Sehat)
  1.10 < Z" ≤ 2.60 → Grey Zone
  Z" ≤ 1.10  → Distress Zone
=============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
import hmac
import io
import re
import time
import traceback
from datetime import datetime
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    classification_report, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# TEKS UI (Indonesia)
# ─────────────────────────────────────────────────────────────────────────────
# Kamus teks untuk semua label, judul, tombol, dan pesan di tampilan aplikasi.
# Tujuannya agar semua teks bisa diubah dengan mudah di satu tempat.

TRANSLATIONS: dict[str, str] = {
    "nav_title":          "Navigasi",
    "nav_go_to":          "Pilih Halaman:",
    "pipeline_progress":  "🔄 Status Pipeline",
    "step_data":          "Input data",
    "step_zscore":        "Z\"-Score dihitung",
    "step_mda":           "MDA dijalankan",
    "step_eval":          "Model dievaluasi",
    "step_rf":            "RF dilatih",
    "model_settings":     "🎛️ Pengaturan Model",
    "train_split":        "Proporsi training (%)",
    "test_split_cap":     "Proporsi testing:",
    "random_seed":        "Random seed",
    "altman_cutoff":      "📌 Cutoff Altman Original",
    "mda_cutoff":         "🆕 Cutoff MDA Baru",
    "app_footer":         "Prediksi Kesulitan Keuangan | Altman Z\"-Score & MDA Baru",

    "page_home":      "🏠 Beranda & Panduan",
    "page_input":     "📥 Input & Scraping Data",
    "page_clean":     "🧹 Pembersihan Data",
    "page_zscore":    "📐 Perhitungan Z\"-Score",
    "page_crosscheck":"🔎 Crosscheck & Verifikasi",
    "page_mda":       "🔬 MDA — Model Koefisien Baru",
    "page_eval":      "📊 Evaluasi & Perbandingan Model",
    "page_rf":        "🌲 Random Forest",
    "page_summary":   "📋 Ringkasan & Laporan",
    "page_quality":   "🔍 Kualitas Data",
    "page_export":    "📤 Export Data",

    "btn_use_data":       "✅ Gunakan sebagai Data Utama",
    "btn_scrape":         "🚀 Mulai Scraping",
    "btn_merge":          "🔗 Gabungkan Upload + Scraping",
    "btn_train_rf":       "🚀 Latih Random Forest",
    "btn_run_mda":        "🔬 Jalankan MDA",
    "btn_summary_excel":  "📊 Buat Ringkasan Excel",
    "btn_dl_summary":     "⬇️ Unduh Ringkasan (Excel)",
    "btn_dl_rf_pred":     "⬇️ Unduh Prediksi RF (Excel)",

    "warn_no_data":       "⚠️ Belum ada data. Jalankan halaman Perhitungan Z\"-Score terlebih dahulu.",
    "warn_no_mda":        "⚠️ Model MDA belum dijalankan. Jalankan halaman MDA — Model Koefisien Baru terlebih dahulu.",



    "metric_accuracy":      "Akurasi (Uji)",
    "metric_cv_mean":       "CV Akurasi (rata-rata)",
    "metric_cv_std":        "CV Std Dev",
    "metric_macro_f1":      "Macro F1 (Uji)",

    "rf_n_trees":         "Jumlah Pohon (n_estimators)",
    "rf_max_depth":       "Kedalaman Maks (max_depth)",
    "rf_min_split":       "Min Sampel Split",
    "rf_min_leaf":        "Min Sampel Daun",
    "rf_max_feat":        "Maks Fitur",
    "rf_class_wt":        "Bobot Kelas",
    "rf_perf_title":      "📊 Performa Model — Random Forest",
    "rf_feat_title":      "🌳 Pentingnya Fitur",
    "rf_cm_title":        "🔲 Confusion Matrix — Random Forest (3-Zona)",
    "rf_pred_title":      "🔮 Prediksi per Perusahaan (Set Uji)",


}


def t(key: str) -> str:
    # Fungsi helper kecil untuk mengambil teks terjemahan dari kamus.
    # Jika kunci tidak ditemukan, tampilkan kunci itu sendiri agar tidak error.
    return TRANSLATIONS.get(key, key)


# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI HALAMAN
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Prediksi Kesulitan Keuangan – Altman Z\" & MDA Baru",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# LOGIN SEDERHANA
# ─────────────────────────────────────────────────────────────────────────────
# Akses aplikasi dibatasi hingga user berhasil login.
# Prioritas akun diambil dari st.secrets["users"], dengan fallback lokal agar
# aplikasi tetap berjalan saat development lokal.

USERS = {
    "admin1": "admin111",
    "admin2": "admin222",
    "admin3": "admin333",
}


def get_users() -> dict[str, str]:
    try:
        secret_users = st.secrets["users"]
        if hasattr(secret_users, "items"):
            users = {str(username): str(password) for username, password in secret_users.items()}
            if users:
                return users
    except Exception:
        pass
    return USERS


def show_login_page() -> None:
    st.markdown("""
    <style>
        .login-wrapper {
            max-width: 420px;
            margin: 7vh auto 0 auto;
            padding: 0 0.5rem;
        }
        .login-card {
            background: white;
            border-radius: 16px;
            padding: 28px 24px 22px 24px;
            border: 1px solid rgba(45, 106, 159, 0.16);
            box-shadow: 0 10px 30px rgba(0,0,0,0.08);
        }
        .login-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #1e3a5f;
            margin-bottom: 0.35rem;
            text-align: center;
        }
        .login-subtitle {
            font-size: 0.95rem;
            color: #5f6c7b;
            margin-bottom: 1.25rem;
            text-align: center;
        }
        .login-note {
            font-size: 0.86rem;
            color: #5f6c7b;
            text-align: center;
            margin-top: 0.75rem;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="login-wrapper">', unsafe_allow_html=True)
    st.markdown("""
    <div class="login-card">
        <div class="login-title">🔐 Login Admin</div>
        <div class="login-subtitle">
            Silakan login untuk mengakses aplikasi prediksi kesulitan keuangan.
        </div>
    """, unsafe_allow_html=True)

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username", placeholder="Masukkan username")
        password = st.text_input("Password", type="password", placeholder="Masukkan password")
        submitted = st.form_submit_button("Login", use_container_width=True)

    if submitted:
        users = get_users()
        valid_password = users.get(username, "")
        if username in users and hmac.compare_digest(str(password), str(valid_password)):
            st.session_state["logged_in"] = True
            st.session_state["username"] = username
            st.success(f"Login berhasil. Selamat datang, {username}.")
            st.rerun()
        else:
            st.session_state["logged_in"] = False
            st.session_state.pop("username", None)
            st.error("Username atau password salah.")

    st.markdown("""
        <div class="login-note">
            Hanya akun admin yang dapat mengakses aplikasi ini.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def require_login() -> None:
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False
    if "username" not in st.session_state:
        st.session_state["username"] = None

    if not st.session_state.get("logged_in", False):
        show_login_page()
        st.stop()


def logout() -> None:
    st.session_state["logged_in"] = False
    st.session_state["username"] = None
    st.rerun()


require_login()

# ─────────────────────────────────────────────────────────────────────────────
# CSS KUSTOM
# ─────────────────────────────────────────────────────────────────────────────
# Gaya tampilan agar aplikasi lebih menarik, rapi, dan mudah dibaca.
# Termasuk warna kartu status, kotak informasi, formula, dan sidebar.
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d6a9f 100%);
        padding: 24px 32px;
        border-radius: 12px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 4px 16px rgba(0,0,0,0.2);
    }
    .main-header h1 { margin: 0; font-size: 1.8rem; }
    .main-header p  { margin: 4px 0 0; opacity: 0.85; font-size: 0.95rem; }

    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 16px 20px;
        border-left: 5px solid #2d6a9f;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 12px;
    }
    .metric-card.distress  { border-left-color: #e74c3c; }
    .metric-card.grey      { border-left-color: #f39c12; }
    .metric-card.safe      { border-left-color: #27ae60; }

    .info-box {
        background: #eaf4fb;
        border: 1px solid #aed6f1;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 16px;
        font-size: 0.9rem;
    }
    .warning-box {
        background: #fef9e7;
        border: 1px solid #f9e79f;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 16px;
        font-size: 0.9rem;
    }
    .success-box {
        background: #eafaf1;
        border: 1px solid #a9dfbf;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 16px;
        font-size: 0.9rem;
    }
    .formula-box {
        background: #f4f6f9;
        border: 1px solid #d5d8dc;
        border-radius: 8px;
        padding: 16px 20px;
        font-family: monospace;
        font-size: 0.9rem;
        margin: 12px 0;
    }
    .mda-box {
        background: #f0f4ff;
        border: 1px solid #7b9fd4;
        border-radius: 8px;
        padding: 16px 20px;
        font-family: monospace;
        font-size: 0.9rem;
        margin: 12px 0;
    }
    .step-header {
        background: #2d6a9f;
        color: white;
        padding: 10px 18px;
        border-radius: 8px;
        font-weight: 600;
        margin-bottom: 16px;
    }
    .stDataFrame { font-size: 0.85rem; }
    div[data-testid="stSidebarNav"] { font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# KONSTANTA
# ─────────────────────────────────────────────────────────────────────────────
# Nilai batas Altman, aturan outlier, dan daftar ticker default.
ALTMAN_SAFE      = 2.60
ALTMAN_DISTRESS  = 1.10
X4_CAP           = 3.0

OUTLIER_RULES = {
    "NI_TA":   (None, None),
    "EBIT_TA": (None, None),
    "CA_CL":   (0,    10),
    "WC_TA":   (-2,   2),
    "TD_TA":   (0,    1.5),
    "TD_CE":   (-10,  10),
    "TL_CE":   (-10,  10),
    "TL_TA":   (0,    2),
    "CFO_TA":  (None, None),
    "CFO_TD":  (None, 3),
    "TR_TA":   (None, None),
}

DEFAULT_TICKERS = [
    ("APLN.JK", "Agung Podomoro Land Tbk."),
    ("ASRI.JK", "Alam Sutera Realty Tbk."),
    ("BAPA.JK", "Bekasi Asri Pemula Tbk."),
    ("BCIP.JK", "Bumi Citra Permai Tbk."),
    ("BEST.JK", "Bekasi Fajar Industrial Estate"),
    ("BIKA.JK", "Binakarya Jaya Abadi Tbk."),
    ("BIPP.JK", "Bhuwanatala Indah Permai Tbk."),
    ("BKDP.JK", "Bukit Darmo Property Tbk"),
    ("BKSL.JK", "Sentul City Tbk."),
    ("BSDE.JK", "Bumi Serpong Damai Tbk."),
    ("COWL.JK", "Cowell Development Tbk."),
    ("CTRA.JK", "Ciputra Development Tbk."),
    ("DART.JK", "Duta Anggada Realty Tbk."),
    ("DILD.JK", "Intiland Development Tbk."),
    ("DMAS.JK", "Puradelta Lestari Tbk."),
    ("DUTI.JK", "Duta Pertiwi Tbk"),
    ("ELTY.JK", "Bakrieland Development Tbk."),
    ("EMDE.JK", "Megapolitan Developments Tbk."),
    ("FMII.JK", "Fortune Mate Indonesia Tbk"),
    ("GAMA.JK", "Aksara Global Development Tbk."),
    ("GMTD.JK", "Gowa Makassar Tourism Development"),
    ("GPRA.JK", "Perdana Gapuraprima Tbk."),
    ("INPP.JK", "Indonesian Paradise Property Tbk."),
    ("JRPT.JK", "Jaya Real Property Tbk."),
    ("KIJA.JK", "Kawasan Industri Jababeka Tbk."),
    ("LCGP.JK", "Eureka Prima Jakarta Tbk."),
    ("LPCK.JK", "Lippo Cikarang Tbk"),
    ("LPKR.JK", "Lippo Karawaci Tbk."),
    ("LPLI.JK", "Star Pacific Tbk"),
    ("MDLN.JK", "Modernland Realty Tbk."),
    ("MKPI.JK", "Metropolitan Kentjana Tbk."),
    ("MMLP.JK", "Mega Manunggal Property Tbk."),
    ("MTLA.JK", "Metropolitan Land Tbk."),
    ("MTSM.JK", "Metro Realty Tbk."),
    ("NIRO.JK", "City Retail Developments Tbk."),
    ("OMRE.JK", "Indonesia Prima Property Tbk"),
    ("PLIN.JK", "Plaza Indonesia Realty Tbk."),
    ("PUDP.JK", "Pudjiadi Prestige Tbk."),
    ("PWON.JK", "Pakuwon Jati Tbk."),
    ("RBMS.JK", "Ristia Bintang Mahkotasejati Tbk."),
    ("RDTX.JK", "Roda Vivatex Tbk"),
    ("RIMO.JK", "Rimo International Lestari Tbk"),
    ("RODA.JK", "Pikko Land Development Tbk."),
    ("SMDM.JK", "Suryamas Dutamakmur Tbk."),
    ("SMRA.JK", "Summarecon Agung Tbk."),
    ("TARA.JK", "Agung Semesta Sejahtera Tbk."),
    ("CSIS.JK", "Cahayasakti Investindo Sukses Tbk."),
    ("ARMY.JK", "Armidian Karyatama Tbk."),
    ("NASA.JK", "Andalan Perkasa Abadi Tbk."),
    ("RISE.JK", "Jaya Sukses Makmur Sentosa Tbk"),
    ("POLL.JK", "Pollux Properties Indonesia Tbk."),
    ("LAND.JK", "Trimitra Propertindo Tbk."),
    ("PANI.JK", "Pantai Indah Kapuk Dua Tbk."),
    ("CITY.JK", "Natura City Developments Tbk."),
    ("MPRO.JK", "Maha Properti Indonesia Tbk."),
    ("SATU.JK", "Kota Satu Properti Tbk."),
    ("URBN.JK", "Urban Jakarta Propertindo Tbk."),
    ("POLI.JK", "Pollux Hotels Group Tbk."),
    ("CPRI.JK", "Capri Nusa Satu Properti Tbk."),
    ("POSA.JK", "Bliss Properti Indonesia Tbk."),
    ("PAMG.JK", "Bima Sakti Pertiwi Tbk."),
    ("BAPI.JK", "Bhakti Agung Propertindo Tbk."),
    ("NZIA.JK", "Nusantara Almazia Tbk."),
    ("REAL.JK", "Repower Asia Indonesia Tbk."),
    ("INDO.JK", "Royalindo Investa Wijaya Tbk."),
    ("TRIN.JK", "Perintis Triniti Properti Tbk."),
    ("KBAG.JK", "Karya Bersama Anugerah Tbk."),
    ("BBSS.JK", "Bumi Benowo Sukses Sejahtera Tbk."),
    ("UANG.JK", "Pakuan Tbk."),
    ("PURI.JK", "Puri Global Sukses Tbk."),
    ("HOMI.JK", "Grand House Mulia Tbk."),
    ("ROCK.JK", "Rockfields Properti Indonesia Tbk."),
    ("ATAP.JK", "Trimitra Prawara Goldland Tbk."),
    ("ADCP.JK", "Adhi Commuter Properti Tbk."),
    ("TRUE.JK", "Triniti Dinamik Tbk."),
    ("IPAC.JK", "Era Graharealty Tbk."),
    ("WINR.JK", "Winner Nusantara Jaya Tbk."),
    ("BSBK.JK", "Wulandari Bangun Laksana Tbk."),
    ("CBPE.JK", "Citra Buana Prasida Tbk."),
    ("VAST.JK", "Vastland Indonesia Tbk."),
    ("SAGE.JK", "Saptausaha Gemilangindah Tbk."),
    ("RELF.JK", "Graha Mitra Asia Tbk."),
    ("HBAT.JK", "Minahasa Membangun Hebat Tbk."),
    ("GRIA.JK", "Ingria Pratama Capitalindo Tbk."),
    ("MSIE.JK", "Multisarana Intan Eduka Tbk."),
    ("KOCI.JK", "Kokoh Exa Nusantara Tbk."),
    ("KSIX.JK", "Kentanix Supra International Tbk."),
    ("CBDK.JK", "Bangun Kosambi Sukses Tbk."),
    ("DADA.JK", "Diamond Citra Propertindo Tbk."),
    ("ASPI.JK", "Andalan Sakti Primaindo Tbk."),
    ("AMAN.JK", "Makmur Berkah Amanda Tbk."),
    ("PPRO.JK", "PP Properti Tbk."),
]

YEARS = [2021, 2022, 2023, 2024]

# ─────────────────────────────────────────────────────────────────────────────
# FUNGSI UTILITAS
# ─────────────────────────────────────────────────────────────────────────────

def to_excel_bytes(df_to_export: pd.DataFrame) -> bytes:
    # Konversi DataFrame ke file Excel dalam format bytes.
    # Digunakan untuk tombol download di seluruh aplikasi.
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_to_export.to_excel(writer, index=False, sheet_name="Data")
    return output.getvalue()


def to_csv_bytes(df_to_export: pd.DataFrame) -> bytes:
    # Konversi DataFrame ke file CSV dalam format bytes.
    # Agar pengguna bisa mengunduh data dalam format .csv.
    return df_to_export.to_csv(index=False).encode("utf-8-sig")
    return df_to_export.to_csv(index=False).encode("utf-8-sig")


def safe_div(numerator, denominator, default=np.nan):
    # Pembagian yang aman: kalau pembagi nol atau NaN, kembalikan nilai default.
    # Hindari error saat menghitung rasio keuangan jika ada data hilang atau nol.
    try:
        if denominator == 0 or pd.isna(denominator):
            return default
        return numerator / denominator
    except Exception:
        return default


def apply_outlier_cap(df: pd.DataFrame) -> pd.DataFrame:
    # Terapkan batas atas/bawah pada kolom rasio keuangan.
    # Ini membantu menangani nilai ekstrem (outlier) sebelum perhitungan model.
    df = df.copy()
    for col, (lo, hi) in OUTLIER_RULES.items():
        if col in df.columns:
            if lo is not None:
                df[col] = df[col].clip(lower=lo)
            if hi is not None:
                df[col] = df[col].clip(upper=hi)
    return df
    df = df.copy()
    for col, (lo, hi) in OUTLIER_RULES.items():
        if col in df.columns:
            if lo is not None:
                df[col] = df[col].clip(lower=lo)
            if hi is not None:
                df[col] = df[col].clip(upper=hi)
    return df


def compute_zscore(row):
    """Hitung Altman Z\"-Score dari satu baris data."""
    # Ambil komponen X1–X4 yang sudah dihitung sebelumnya.
    x1 = row.get("X1_WC_TA",   np.nan)
    x2 = row.get("X2_RE_TA",   np.nan)
    x3 = row.get("X3_EBIT_TA", np.nan)
    x4 = row.get("X4_BVE_TL",  np.nan)
    if any(pd.isna(v) for v in [x1, x2, x3, x4]):
        return np.nan
    return 6.56*x1 + 3.26*x2 + 6.72*x3 + 1.05*x4


def classify_altman(z, custom_safe=None, custom_distress=None):
    # Klasifikasikan Z"-Score sesuai cutoff Altman.
    # Jika nilai z tidak valid, beri label 'Tidak Dapat Dihitung'.
    safe_cut     = custom_safe     if custom_safe     is not None else ALTMAN_SAFE
    distress_cut = custom_distress if custom_distress is not None else ALTMAN_DISTRESS
    if pd.isna(z):
        return "Tidak Dapat Dihitung"
    if z > safe_cut:
        return "Sehat"
    if z > distress_cut:
        return "Grey Zone"
    return "Distress"


def classify_3zona(z, c_low, c_high):
    """Klasifikasi 3-zona berdasarkan cutoff bawah (c_low) dan atas (c_high)."""
    if pd.isna(z) or c_low is None or c_high is None:
        return "Tidak Dapat Dihitung"
    if z > c_high:
        return "Sehat"
    if z >= c_low:
        return "Grey Zone"
    return "Distress"


def color_classification(val):
    # Warna latar untuk klasifikasi agar tabel lebih mudah dibaca.
    colors = {
        "Sehat":   "background-color: #d5f5e3; color: #1e8449;",
        "Grey Zone": "background-color: #fef9e7; color: #b7770d;",
        "Distress": "background-color: #fadbd8; color: #c0392b;",
    }
    return colors.get(val, "")


# ─────────────────────────────────────────────────────────────────────────────
# FLEXIBLE EXCEL / CSV PARSER
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

COLUMN_ALIASES = {
    "Ticker": ["ticker", "kode", "kode_saham", "kode saham", "stock_code", "stock code",
               "emiten", "saham", "symbol", "sym"],
    "Nama_Perusahaan": ["nama_perusahaan", "nama perusahaan", "nama", "company", "company_name",
                        "company name", "perusahaan", "issuer", "emiten_name"],
    "Tahun": ["tahun", "year", "yr", "periode", "period", "fiscal_year",
              "fiscal year", "tahun_laporan", "reporting_year"],
    "EBIT": ["ebit", "laba_operasi", "laba operasi", "operating_income", "operating income",
             "earnings_before_interest_tax", "laba sebelum bunga dan pajak", "laba_sebelum_bunga_pajak"],
    "TA": ["ta", "total_assets", "total assets", "total_aset", "total aset",
           "jumlah_aset", "jumlah aset", "aset", "assets", "total_aktiva", "total aktiva", "aktiva"],
    "CA": ["ca", "current_assets", "current assets", "aset_lancar", "aset lancar",
           "aktiva_lancar", "aktiva lancar"],
    "TL": ["tl", "total_liabilities", "total liabilities",
           "total_liabilities_net_minority_interest", "total liabilities net minority interest",
           "total_kewajiban", "total kewajiban", "jumlah_liabilitas", "jumlah liabilitas",
           "total_utang", "total_hutang", "liabilitas", "liabilities"],
    "CL": ["cl", "current_liabilities", "current liabilities", "liabilitas_lancar",
           "liabilitas lancar", "kewajiban_lancar", "kewajiban lancar", "utang_lancar", "hutang_lancar"],
    "CE": ["ce", "common_stock_equity", "common stock equity", "stockholders_equity",
           "stockholders equity", "total_equity", "total equity", "ekuitas",
           "ekuitas_pemegang_saham", "ekuitas pemegang saham", "book_value_equity",
           "book value equity", "shareholders_equity", "shareholders equity", "modal", "modal_sendiri"],
    "RE": ["re", "retained_earnings", "retained earnings", "laba_ditahan", "laba ditahan",
           "saldo_laba", "saldo laba", "retained_deficit", "accumulated_deficit"],
    "WC": ["wc", "working_capital", "working capital", "modal_kerja", "modal kerja",
           "net_working_capital"],
    "CFO": ["cfo", "cash_flow_operations", "cash flow operations", "operating_cash_flow",
            "operating cash flow", "cash_flows_from_operating", "cash flows from operating",
            "arus_kas_operasi", "arus kas operasi", "kas_dari_operasi", "kas dari operasi",
            "cash_flowsfromusedin_operating_activities_direct", "net_cash_operating"],
    "TR": ["tr", "total_revenue", "total revenue", "pendapatan", "pendapatan_total",
           "pendapatan total", "revenue", "revenues", "net_revenue", "penjualan",
           "total_penjualan", "total penjualan", "sales", "net_sales"],
    "NI": ["ni", "net_income", "net income", "laba_bersih", "laba bersih", "profit",
           "net_profit", "earnings", "net_earnings", "laba_rugi_bersih", "laba rugi bersih"],
    "TD": ["td", "total_debt", "total debt", "total_utang_berbunga", "total utang berbunga",
           "interest_bearing_debt", "financial_debt", "hutang_berbunga", "utang_berbunga"],
    "INT": ["int", "interest_expense", "interest expense", "beban_bunga", "beban bunga",
            "interest", "finance_cost", "finance cost", "biaya_bunga", "biaya bunga"],
}

NULLABLE_COLS = {"INT", "TD", "WC", "TR"}

PRECOMPUTED_RATIOS = {
    "NI_TA": "NI_TA", "EBIT_TA": "EBIT_TA", "CA_CL": "CA_CL",
    "WC_TA": "WC_TA", "TD_TA": "TD_TA", "TD_CE": "TD_CE",
    "TL_CE": "TL_CE", "TL_TA": "TL_TA", "CFO_TA": "CFO_TA",
    "CFO_TD": "CFO_TD", "TR_TA": "TR_TA",
    'Z"': "Z_Score_File", 'z"': "Z_Score_File",
    "zscore": "Z_Score_File", "z_score": "Z_Score_File",
    "distress": "Distress_File", 'status_z"': "Status_Z_File",
    'status z"': "Status_Z_File",
}


def _normalize_col(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _detect_header_row(df_raw: pd.DataFrame) -> int:
    keywords = {"ticker", "ebit", "ta", "ca", "tl", "cl", "ni", "cfo",
                "total_assets", "net_income", "year", "tahun"}
    for i, row in df_raw.iterrows():
        vals = {_normalize_col(str(v)) for v in row.values if pd.notna(v)}
        if len(vals & keywords) >= 3:
            return i
    return 0


def _find_best_sheet(xl: pd.ExcelFile) -> str:
    keywords = ["properti", "data", "keuangan", "financial", "sheet1",
                "laporan", "input", "main", "hasil"]
    sheets = xl.sheet_names
    for kw in keywords:
        for s in sheets:
            if kw in s.lower():
                return s
    best, best_cols = sheets[0], 0
    for s in sheets:
        try:
            tmp = xl.parse(s, nrows=3)
            if len(tmp.columns) > best_cols:
                best, best_cols = s, len(tmp.columns)
        except Exception:
            pass
    return best


def parse_uploaded_file(uploaded_file) -> tuple:
    # Baca file upload (CSV/Excel) dan normalisasi nama kolom secara fleksibel.
    # Hasilnya adalah DataFrame dengan nama kolom internal yang digunakan oleh aplikasi.
    fname = uploaded_file.name.lower()
    if fname.endswith(".csv"):
        for enc in ["utf-8", "utf-8-sig", "latin1", "cp1252"]:
            try:
                uploaded_file.seek(0)
                df_raw = pd.read_csv(uploaded_file, encoding=enc, header=None)
                break
            except Exception:
                continue
        else:
            raise ValueError("Tidak dapat membaca file CSV.")
        sheet_used = "CSV"
    elif fname.endswith((".xlsx", ".xlsm")):
        uploaded_file.seek(0)
        xl = pd.ExcelFile(uploaded_file, engine="openpyxl")
        sheet_used = _find_best_sheet(xl)
        df_raw = xl.parse(sheet_used, header=None)
    elif fname.endswith(".xls"):
        uploaded_file.seek(0)
        xl = pd.ExcelFile(uploaded_file, engine="xlrd")
        sheet_used = _find_best_sheet(xl)
        df_raw = xl.parse(sheet_used, header=None)
    else:
        raise ValueError(f"Format tidak didukung: {fname}")

    header_row = _detect_header_row(df_raw)
    df = df_raw.iloc[header_row:].copy()
    df.columns = df.iloc[0]
    df = df.iloc[1:].reset_index(drop=True)
    df = df.loc[:, df.columns.notna()]
    df = df.loc[:, ~(df.columns.astype(str).str.strip() == "")]
    df = df.dropna(how="all")

    alias_lookup: dict[str, str] = {}
    for internal, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            alias_lookup[_normalize_col(alias)] = internal
        alias_lookup[_normalize_col(internal)] = internal
    for file_col, internal_col in PRECOMPUTED_RATIOS.items():
        alias_lookup[_normalize_col(file_col)] = internal_col

    rename_map = {}
    mapped = []
    unmapped = []
    for col in df.columns:
        normalized = _normalize_col(str(col))
        if normalized in alias_lookup:
            internal = alias_lookup[normalized]
            rename_map[col] = internal
            mapped.append((str(col), internal))
        else:
            unmapped.append(str(col))
    df = df.rename(columns=rename_map)

    if "Tahun" in df.columns:
        def _parse_year(v):
            if pd.isna(v): return np.nan
            if isinstance(v, (int, float)):
                yr = int(v)
                return yr if 2000 <= yr <= 2100 else np.nan
            if hasattr(v, "year"): return v.year
            s = str(v).strip()
            m = re.search(r"(20\d{2})", s)
            if m: return int(m.group(1))
            return np.nan
        df["Tahun"] = df["Tahun"].apply(_parse_year)
        df = df[df["Tahun"].notna()].copy()
        df["Tahun"] = df["Tahun"].astype(int)

    if "Ticker" in df.columns:
        df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
        df = df[~df["Ticker"].isin(["NAN", "NONE", "", "TICKER"])].copy()

    numeric_internals = set(COLUMN_ALIASES.keys()) - {"Ticker", "Nama_Perusahaan", "Tahun"}
    numeric_internals |= set(PRECOMPUTED_RATIOS.values())
    for col in df.columns:
        if col in numeric_internals:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in NULLABLE_COLS:
        if col not in df.columns:
            df[col] = 0.0

    if "WC" not in df.columns and "CA" in df.columns and "CL" in df.columns:
        df["WC"] = df["CA"] - df["CL"]
        mapped.append(("(dihitung: CA - CL)", "WC"))

    FINAL_RENAME = {
        "TA": "Total_Assets", "TL": "Total_Liabilities",
        "CA": "Current_Assets", "CL": "Current_Liabilities",
        "CE": "Stockholders_Equity", "RE": "Retained_Earnings",
        "WC": "Working_Capital", "NI": "Net_Income",
        "INT": "Interest_Expense", "TR": "Total_Revenue", "TD": "Total_Debt",
    }
    df = df.rename(columns=FINAL_RENAME)

    mapped_final = []
    for orig, internal in mapped:
        final = FINAL_RENAME.get(internal, internal)
        mapped_final.append((orig, final))

    return df, mapped_final, unmapped, sheet_used


# ─────────────────────────────────────────────────────────────────────────────
# SCRAPING YAHOO FINANCE
# Fungsi: _get_statement, _get_val, _extract_year_data, fetch_annual_financials
# ─────────────────────────────────────────────────────────────────────────────
# Bagian ini mengambil laporan keuangan tahunan dari Yahoo Finance secara otomatis.
# Data ini dipakai untuk membangun rasio X1–X4 ketika pengguna memilih scraping.


def _get_statement(tk, stmt_type: str, annual: bool = True):
    """Ambil DataFrame laporan keuangan dari yfinance (API baru).
    stmt_type: 'income', 'balance', 'cash'
    Mengembalikan DataFrame atau DataFrame kosong jika gagal.
    """
    try:
        if stmt_type == "income":
            df = tk.income_stmt if annual else tk.quarterly_income_stmt
        elif stmt_type == "balance":
            df = tk.balance_sheet if annual else tk.quarterly_balance_sheet
        else:  # cash
            df = tk.cashflow if annual else tk.quarterly_cashflow
        if df is None or df.empty:
            return pd.DataFrame()
        return df
    except Exception:
        return pd.DataFrame()


def _get_val(df: pd.DataFrame, keys: list, year: int) -> float:
    """Ambil nilai dari DataFrame laporan keuangan yfinance untuk tahun tertentu.
    Mencari kolom yang year-nya cocok (toleransi ±1 hari untuk fiscal year end).
    """
    if df is None or df.empty:
        return np.nan
    # Cari kolom yang cocok dengan tahun
    cols = [c for c in df.columns if hasattr(c, 'year') and c.year == year]
    if not cols:
        # Toleransi: 31 Des tahun sebelumnya (beberapa emiten Indonesia FY end = 31 Des)
        cols = [c for c in df.columns if hasattr(c, 'year') and c.year == year - 1
                and hasattr(c, 'month') and c.month == 12]
    if not cols:
        cols = [c for c in df.columns if str(year) in str(c)]
    if not cols:
        return np.nan
    col = cols[0]
    for k in keys:
        # Exact match
        if k in df.index:
            v = df.loc[k, col]
            if not pd.isna(v):
                return float(v)
        # Partial match (case-insensitive)
        matches = [i for i in df.index if k.lower() in str(i).lower()]
        for m in matches:
            v = df.loc[m, col]
            if not pd.isna(v):
                return float(v)
    return np.nan


def _extract_year_data(inc, bs, cf, yr: int, data_source: str) -> dict:
    """Ekstrak semua variabel keuangan untuk satu tahun dari tiga DataFrame."""
    # Field names sesuai yfinance >= 0.2.x (verified dengan BSDE.JK)
    net_income   = _get_val(inc, [
        "Net Income",
        "Net Income Common Stockholders",
        "Net Income From Continuing Operation Net Minority Interest",
        "NetIncome",
    ], yr)
    ebit         = _get_val(inc, [
        "EBIT",
        "Operating Income",
        "Operating Income Or Loss",
        "Pretax Income",
    ], yr)
    interest_exp = _get_val(inc, [
        "Interest Expense",
        "Interest Expense Non Operating",
        "Net Non Operating Interest Income Expense",
        "InterestExpense",
    ], yr)
    if not pd.isna(interest_exp):
        interest_exp = abs(interest_exp)
    total_rev    = _get_val(inc, [
        "Total Revenue", "Revenue", "TotalRevenue",
    ], yr)

    # Balance sheet — yfinance 0.2.x sudah kalkulasi Working Capital langsung
    working_cap  = _get_val(bs, ["Working Capital"], yr)
    total_assets  = _get_val(bs, ["Total Assets", "TotalAssets"], yr)
    total_liab    = _get_val(bs, [
        "Total Liabilities Net Minority Interest",
        "Total Liab", "TotalLiabilities",
    ], yr)
    current_assets = _get_val(bs, [
        "Current Assets", "Total Current Assets", "TotalCurrentAssets",
    ], yr)
    current_liab   = _get_val(bs, [
        "Current Liabilities", "Total Current Liabilities", "TotalCurrentLiabilities",
    ], yr)
    retained_earn  = _get_val(bs, [
        "Retained Earnings", "RetainedEarnings",
        "Retained Earnings Total Equity",
    ], yr)
    equity         = _get_val(bs, [
        "Common Stock Equity",          # ← ada di BSDE.JK
        "Stockholders Equity",
        "Total Equity Gross Minority Interest",
        "Total Equity", "StockholdersEquity",
    ], yr)
    cfo            = _get_val(cf, [
        "Operating Cash Flow",
        "Cash From Operations",
        "Net Cash From Operating Activities",
        "Cash Flows From Operations",
        "Total Cash From Operating Activities",
    ], yr)
    total_debt     = _get_val(bs, [
        "Total Debt", "Net Debt",
        "Long Term Debt And Capital Lease Obligation",
    ], yr)

    # Hitung Working Capital dari current assets/liab jika tidak tersedia langsung
    if pd.isna(working_cap):
        if not pd.isna(current_assets) and not pd.isna(current_liab):
            working_cap = current_assets - current_liab

    # Fallback: hitung total_liab dari total_assets - equity
    if pd.isna(total_liab) and not pd.isna(total_assets) and not pd.isna(equity):
        total_liab = total_assets - equity

    ta   = total_assets
    tl   = total_liab
    re_  = retained_earn
    eb   = ebit
    ce   = equity
    wc_  = working_cap
    cfo_ = cfo

    # Hitung rasio dengan safe_div, terapkan capping konsisten dengan halaman Z-Score
    x1_raw = safe_div(wc_, ta)
    x1 = float(np.clip(x1_raw, -2, 2)) if not pd.isna(x1_raw) else np.nan
    x2 = safe_div(re_, ta)
    x3 = safe_div(eb,  ta)
    x4_raw = safe_div(ce, tl)
    x4 = float(np.clip(x4_raw, None, X4_CAP)) if not pd.isna(x4_raw) else np.nan

    zscore = None
    if not any(pd.isna(v) for v in [x1, x2, x3, x4]):
        zscore = 6.56*x1 + 3.26*x2 + 6.72*x3 + 1.05*x4

    return {
        "Total_Assets": ta, "Total_Liabilities": tl,
        "Current_Assets": current_assets, "Current_Liabilities": current_liab,
        "Retained_Earnings": re_, "Stockholders_Equity": ce,
        "Working_Capital": wc_, "EBIT": eb, "Net_Income": net_income,
        "CFO": cfo_, "Total_Revenue": total_rev,
        "Total_Debt": total_debt if not pd.isna(total_debt) else 0,
        "Interest_Expense": interest_exp if not pd.isna(interest_exp) else 0,
        "X1_WC_TA": x1, "X2_RE_TA": x2, "X3_EBIT_TA": x3, "X4_BVE_TL": x4,
        "Z_Score": zscore,
        "NI_TA":   safe_div(net_income, ta),
        "EBIT_TA": safe_div(eb, ta),
        "CFO_TA":  safe_div(cfo_, ta),
        "TL_TA":   safe_div(tl, ta),
        "TIE":     safe_div(eb, interest_exp) if not pd.isna(interest_exp) and interest_exp != 0 else np.nan,
        "Data_Source": data_source,
    }


def fetch_annual_financials(ticker_str: str, years: list) -> dict:
    """Scraping data keuangan tahunan dari Yahoo Finance (yfinance API baru).
    Dengan fallback ke data kuartalan jika data tahunan tidak tersedia,
    retry logic, dan delay yang aman untuk menghindari rate limit.
    """
    results = {}
    max_retries = 3
    retry_delay = 2.0  # detik

    for attempt in range(max_retries):
        try:
            tk = yf.Ticker(ticker_str)

            # Ambil data tahunan
            inc_a = _get_statement(tk, "income",  annual=True)
            bs_a  = _get_statement(tk, "balance", annual=True)
            cf_a  = _get_statement(tk, "cash",    annual=True)

            # Ambil data kuartalan (fallback)
            inc_q = _get_statement(tk, "income",  annual=False)
            bs_q  = _get_statement(tk, "balance", annual=False)
            cf_q  = _get_statement(tk, "cash",    annual=False)

            # Cek apakah ada data sama sekali
            has_any = not (inc_a.empty and bs_a.empty and inc_q.empty and bs_q.empty)
            if not has_any:
                results["_error"] = f"Tidak ada data laporan keuangan tersedia untuk {ticker_str}"
                return results

            for yr in years:
                # Coba tahunan dulu
                yr_data = _extract_year_data(inc_a, bs_a, cf_a, yr, "annual")

                # Cek apakah data tahunan cukup (minimal Total_Assets tidak NaN)
                if pd.isna(yr_data.get("Total_Assets")):
                    # Fallback ke kuartalan
                    yr_data = _extract_year_data(inc_q, bs_q, cf_q, yr, "quarterly_fallback")

                # Cek ulang — jika masih NaN, tandai sebagai gagal
                if pd.isna(yr_data.get("Total_Assets")):
                    results[yr] = {"_error": f"Data tidak tersedia (annual + quarterly) untuk {ticker_str} tahun {yr}"}
                else:
                    results[yr] = yr_data

            return results  # sukses, keluar dari retry loop

        except Exception as e:
            err_msg = str(e)
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (attempt + 1))
                continue
            else:
                results["_error"] = f"Gagal setelah {max_retries} percobaan: {err_msg}"

    return results


def build_ratios_from_raw(raw: dict) -> dict:
    # Bangun rasio tambahan dari data mentah hasil scraping.
    # Rasio ini ditambahkan untuk mendukung evaluasi dan fitur model.
    ta   = raw.get("Total_Assets")
    tl   = raw.get("Total_Liabilities")
    wc   = raw.get("Working_Capital")
    re_  = raw.get("Retained_Earnings")
    ebit = raw.get("EBIT")
    ce   = raw.get("Stockholders_Equity")
    cfo  = raw.get("CFO")
    ni   = raw.get("Net_Income")
    td   = raw.get("Total_Debt", 0)
    ie   = raw.get("Interest_Expense", 0)

    return {
        "NI_TA":   safe_div(ni,   ta),
        "EBIT_TA": safe_div(ebit, ta),
        "CFO_TA":  safe_div(cfo,  ta),
        "TL_TA":   safe_div(tl,   ta),
        "TIE":     safe_div(ebit, ie) if ie and ie != 0 else np.nan,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GROUND TRUTH
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# GROUND TRUTH
# ─────────────────────────────────────────────────────────────────────────────
# Hitung label kondisi aktual berdasarkan kriteria finansial.
# Label ini menjadi kebenaran referensi bagi evaluasi model.

def compute_ground_truth(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hitung kondisi aktual (ground truth) per baris.
    Distress = memenuhi >= 2 dari 4 kriteria:
      1. NI negatif 2 tahun berturut-turut (per ticker)
      2. CFO < 0
      3. TIE < 1  (EBIT/Interest < 1)
      4. Stockholders_Equity < 0
    """
    df = df.copy().sort_values(["Ticker", "Tahun"])

    # K1: Net Income negatif 2 tahun berturut-turut
    if "Net_Income" in df.columns:
        ni_series = pd.to_numeric(df["Net_Income"], errors="coerce").fillna(0)
        df["_NI_neg"]  = ni_series < 0
        df["_NI_prev_neg"] = df.groupby("Ticker")["_NI_neg"].shift(1).fillna(False)
        df["K1_NI_2y"] = (df["_NI_neg"] & df["_NI_prev_neg"]).astype(int)
        df.drop(columns=["_NI_neg", "_NI_prev_neg"], inplace=True)
    else:
        df["K1_NI_2y"] = 0

    # K2: CFO negatif
    if "CFO" in df.columns:
        cfo_series = pd.to_numeric(df["CFO"], errors="coerce").fillna(0)
        df["K2_CFO_neg"] = (cfo_series < 0).astype(int)
    else:
        df["K2_CFO_neg"] = 0

    # K3: TIE < 1 (hanya jika ada beban bunga)
    if "TIE_CALC" in df.columns:
        tie_series = pd.to_numeric(df["TIE_CALC"], errors="coerce")
    elif "TIE" in df.columns:
        tie_series = pd.to_numeric(df["TIE"], errors="coerce")
    else:
        int_exp = pd.to_numeric(df.get("Interest_Expense", pd.Series(0, index=df.index)), errors="coerce").fillna(0)
        ebit_s  = pd.to_numeric(df.get("EBIT", pd.Series(np.nan, index=df.index)), errors="coerce")
        tie_series = pd.Series(np.where(int_exp == 0, np.nan, ebit_s / int_exp.replace(0, np.nan)), index=df.index)

    int_exp_check = pd.to_numeric(df.get("Interest_Expense", pd.Series(0, index=df.index)), errors="coerce").fillna(0)
    df["K3_TIE_lt1"] = np.where(
        int_exp_check == 0, 0,
        np.where(tie_series.isna(), 0, (tie_series < 1).astype(int))
    )

    # K4: Ekuitas negatif
    if "Stockholders_Equity" in df.columns:
        eq_series = pd.to_numeric(df["Stockholders_Equity"], errors="coerce").fillna(0)
        df["K4_EQ_neg"] = (eq_series < 0).astype(int)
    else:
        df["K4_EQ_neg"] = 0

    df["Kriteria_Distress"] = df[["K1_NI_2y", "K2_CFO_neg", "K3_TIE_lt1", "K4_EQ_neg"]].sum(axis=1)
    df["Ground_Truth"]      = (df["Kriteria_Distress"] >= 2).astype(int)
    df["Kondisi_Aktual"]    = df["Ground_Truth"].map({0: "Non-Distress", 1: "Distress"})

    return df




def kriteria_to_zona(k) -> str:
    """Konversi jumlah kriteria distress (0/1/>=2) menjadi label 3-zona.
    Digunakan oleh halaman RF dan Evaluasi (3-zona Ground Truth).
    """
    if pd.isna(k):
        return np.nan
    k = int(k)
    if k == 0:   return "Sehat"
    if k == 1:   return "Grey Zone"
    return "Distress"

# ─────────────────────────────────────────────────────────────────────────────
# MDA (Multiple Discriminant Analysis) — FUNGSI INTI
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# MDA (Multiple Discriminant Analysis) — FUNGSI INTI
# ─────────────────────────────────────────────────────────────────────────────
# Hitung koefisien MDA baru berdasarkan data training.
# Fungsi ini menghasilkan formula Z_MDA dan cutoff 3-zona.

def run_mda(df_train: pd.DataFrame, feat_cols: list) -> dict:
    """
    Jalankan MDA/LDA pada data training untuk mencari koefisien baru.

    Normalisasi arah: setelah LDA fit, jika centroid Distress > centroid Non-Distress
    (arah "terbalik"), koefisien dan intercept dibalik tandanya sehingga secara
    konvensi Z_MDA rendah selalu = Distress, Z_MDA tinggi selalu = Sehat —
    konsisten dengan Altman. Ini murni normalisasi presentasi; hasil klasifikasi
    dan semua metrik evaluasi tidak berubah sama sekali.

    Parameter:
        df_train   : DataFrame training yang sudah memiliki X1-X4 dan Ground_Truth
        feat_cols  : list nama kolom fitur [X1, X2, X3, X4]

    Return dict berisi:
        lda, coef, coef_raw, intercept, intercept_raw, was_flipped,
        c_opt, c_low, c_high, centroid_dist, centroid_safe,
        dist_is_low (selalu True), feat_cols, n_train, n_distress, n_safe,
        z_mda_train, y_train, df_train_with_z, z_tn, z_tp, z_bd
    """
    df = df_train.copy().dropna(subset=feat_cols + ["Ground_Truth"])
    X  = df[feat_cols].values
    y  = df["Ground_Truth"].astype(int).values

    if len(np.unique(y)) < 2:
        raise ValueError("Data training hanya memiliki satu kelas. Pastikan ada data Distress dan Non-Distress.")

    # ── Langkah 1: Fit LDA (tanpa standardisasi, konsisten dengan Altman) ──────
    lda = LinearDiscriminantAnalysis(solver="svd")
    lda.fit(X, y)

    coef_raw      = pd.Series(lda.coef_[0].copy(), index=feat_cols)
    intercept_raw = float(lda.intercept_[0])

    # ── Langkah 2: Hitung Z_MDA dengan koefisien original untuk cek arah ──────────
    z_raw         = X @ coef_raw.values + intercept_raw
    centroid_dist_raw = z_raw[y == 1].mean()
    centroid_safe_raw = z_raw[y == 0].mean()

    # ── Langkah 3: Normalisasi arah ───────────────────────────────────────────
    # Jika centroid Distress > centroid Non-Distress (arah terbalik dari Altman),
    # balik semua tanda: Z_norm = -Z_raw.
    # Matematika: -Z = -(a*X1 + b*X2 + ... + c0) = (-a)*X1 + (-b)*X2 + ... + (-c0)
    # Klasifikasi identik karena aturan < / > ikut terbalik bersama cutoff.
    was_flipped = centroid_dist_raw > centroid_safe_raw
    sign        = -1.0 if was_flipped else 1.0

    coef      = coef_raw * sign
    intercept = intercept_raw * sign

    # Update objek LDA agar transform/predict konsisten
    lda.coef_[0]      = coef.values
    lda.intercept_[0] = intercept

    # ── Langkah 4: Hitung Z_MDA ternormalisasi ────────────────────────────────
    df["Z_MDA"] = X @ coef.values + intercept

    # ── Langkah 5: Centroid setelah normalisasi (Distress selalu lebih rendah) ─
    centroid_dist = df[df["Ground_Truth"] == 1]["Z_MDA"].mean()
    centroid_safe = df[df["Ground_Truth"] == 0]["Z_MDA"].mean()

    # ── Langkah 6: Cutoff biner = titik tengah dua centroid ───────────────────
    c_opt = (centroid_dist + centroid_safe) / 2

    # ── Langkah 7: Prediksi biner (Z_MDA < c_opt = Distress, selalu) ─────────
    df["_pred_bin"] = (df["Z_MDA"] < c_opt).astype(int)

    actual = df["Ground_Truth"].astype(int)
    pred   = df["_pred_bin"]

    mask_tn = (actual == 0) & (pred == 0)   # TN: benar-benar Sehat
    mask_tp = (actual == 1) & (pred == 1)   # TP: benar-benar Distress
    mask_bd = ~(mask_tn | mask_tp)          # BD: batas (FP + FN)

    z_tn = df.loc[mask_tn, "Z_MDA"]
    z_tp = df.loc[mask_tp, "Z_MDA"]
    z_bd = df.loc[mask_bd, "Z_MDA"]

    # ── Langkah 8: Boundary-midpoint untuk 3 zona ─────────────────────────────
    # Arah selalu normal: Sehat = Z tinggi, Distress = Z rendah
    # c_high = midpoint(TN.min, BD.max) -> batas bawah zona Sehat
    # c_low  = midpoint(BD.min, TP.max) -> batas atas zona Distress
    c_high = (z_tn.min() + z_bd.max()) / 2 if (not z_tn.empty and not z_bd.empty) else c_opt + 0.5
    c_low  = (z_bd.min() + z_tp.max()) / 2 if (not z_bd.empty and not z_tp.empty) else c_opt - 0.5

    if c_low >= c_high:
        margin = max(abs(c_opt) * 0.15, 0.3)
        c_low  = c_opt - margin
        c_high = c_opt + margin

    return {
        "lda":           lda,
        "coef":          coef,
        "coef_raw":      coef_raw,
        "intercept":     intercept,
        "intercept_raw": intercept_raw,
        "was_flipped":   was_flipped,
        "c_opt":         c_opt,
        "c_low":         c_low,
        "c_high":        c_high,
        "centroid_dist": centroid_dist,
        "centroid_safe": centroid_safe,
        "dist_is_low":   True,
        "feat_cols":     feat_cols,
        "n_train":       len(df),
        "n_distress":    int(y.sum()),
        "n_safe":        int((y == 0).sum()),
        "z_mda_train":   df["Z_MDA"].values,
        "y_train":       y,
        "df_train_with_z": df[["Z_MDA", "Ground_Truth", "_pred_bin"]].copy(),
        "z_tn": z_tn, "z_tp": z_tp, "z_bd": z_bd,
    }


def classify_mda_zona(z, c_low: float, c_high: float, dist_is_low: bool = True) -> str:
    """
    Klasifikasi Z_MDA menjadi 3 zona.
    Setelah normalisasi arah di run_mda(), dist_is_low selalu True:
      Z_MDA > c_high  -> Sehat
      c_low <= Z_MDA <= c_high -> Grey Zone
      Z_MDA < c_low   -> Distress
    Parameter dist_is_low dipertahankan untuk kompatibilitas.
    """
    if pd.isna(z) or c_low is None or c_high is None:
        return "Tidak Dapat Dihitung"
    if z > c_high: return "Sehat"
    if z >= c_low: return "Grey Zone"
    return "Distress"


def predict_mda(lda, feat_cols: list, df: pd.DataFrame,
                c_low: float, c_high: float, dist_is_low: bool) -> pd.Series:
    """
    Hitung Z_MDA dan klasifikasi 3-zona untuk semua baris di df.
    """
    X = df[feat_cols].values
    z_mda = X @ lda.coef_[0] + lda.intercept_[0]
    df = df.copy()
    df["Z_MDA"] = z_mda
    df["Klasifikasi_MDA"] = df["Z_MDA"].apply(
        lambda z: classify_mda_zona(z, c_low, c_high, dist_is_low)
    )
    return df[["Z_MDA", "Klasifikasi_MDA"]]


# ─────────────────────────────────────────────────────────────────────────────
# ANALISIS KUALITAS DATA
# ─────────────────────────────────────────────────────────────────────────────
# Buat ringkasan kualitas data per kolom: missing, nol, dan kelengkapan.

def compute_data_quality(df: pd.DataFrame) -> pd.DataFrame:
    x_cols = []
    for col in ["X1_WC_TA", "X2_RE_TA", "X3_EBIT_TA", "X4_BVE_TL"]:
        if col in df.columns:
            x_cols.append(col)
    cols_of_interest = x_cols + [
        "Net_Income", "CFO", "Stockholders_Equity",
        "Total_Assets", "Total_Liabilities", "EBIT",
        "Interest_Expense", "Total_Revenue", "Z_Score", "Z_MDA"
    ]
    cols_exist = [c for c in cols_of_interest if c in df.columns]
    quality_rows = []
    for col in cols_exist:
        total    = len(df)
        missing  = df[col].isna().sum()
        zero_val = (df[col] == 0).sum()
        complete = total - missing
        quality_rows.append({
            "Kolom":          col,
            "Total Data":     total,
            "Data Lengkap":   complete,
            "Data Kosong":    missing,
            "Nilai Nol":      zero_val,
            "Kelengkapan (%)": round(complete / total * 100, 1) if total > 0 else 0,
        })
    return pd.DataFrame(quality_rows)


# ─────────────────────────────────────────────────────────────────────────────
# INISIALISASI SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────

for key in [
    "df_final", "df_upload", "df_scraped",
    "df_train", "df_test",
    "train_pct_used", "test_pct_used",
    "mda_result",       # hasil run_mda()
    "eval_results",
    "scraping_log",
    "rf_model", "rf_feature_importance", "rf_results", "rf_trained_on",
    "scraping_confirmed",
]:
    if key not in st.session_state:
        st.session_state[key] = None

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
# Bagian judul utama aplikasi, tampilan atas yang memberi konteks pengguna.

st.markdown("""
<div class="main-header">
  <h1>📊 Prediksi Kesulitan Keuangan — Altman Z"-Score & MDA Baru</h1>
  <p>Model Altman Original · MDA Koefisien Baru · Random Forest · Perbandingan 3 Model</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
# Panel samping untuk navigasi, progress pipeline, dan pengaturan model.

with st.sidebar:
    st.markdown(f"## 📊 {t('nav_title')}")
    st.caption(f"Login sebagai: {st.session_state.get('username', '-')}")
    if st.button("Logout", use_container_width=True):
        logout()

    st.markdown("---")

    page = st.radio(t("nav_go_to"), [
        t("page_home"),
        t("page_input"),
        t("page_clean"),
        t("page_zscore"),
        t("page_crosscheck"),
        t("page_mda"),
        t("page_eval"),
        t("page_rf"),
        t("page_summary"),
        t("page_quality"),
        t("page_export"),
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown(t("pipeline_progress"))

    _has_data  = st.session_state.get("df_final") is not None
    _has_mda   = st.session_state.get("mda_result") is not None
    _has_eval  = st.session_state.get("eval_results") is not None
    _has_rf    = st.session_state.get("rf_results") is not None

    def _step(icon, label, done):
        color = "#27ae60" if done else "#bdc3c7"
        check = "✅" if done else "⬜"
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0;">'
            f'<span style="font-size:1.1em">{check}</span>'
            f'<span style="color:{color};font-size:0.9em">{icon} {label}</span>'
            f'</div>',
            unsafe_allow_html=True
        )

    _step("📥", t("step_data"),   _has_data)
    _df_chk = st.session_state.get("df_final")
    _has_zscore = (_df_chk is not None) and ("Z_Score" in _df_chk.columns)
    _step("📐", t("step_zscore"), _has_zscore)
    _step("🔬", t("step_mda"),   _has_mda)
    _step("📊", t("step_eval"),   _has_eval)
    _step("🌲", t("step_rf"),     _has_rf)

    st.markdown("---")
    st.markdown(f"### {t('model_settings')}")
    train_pct = st.slider(t("train_split"), 50, 90, 70, 5)
    test_pct  = 100 - train_pct
    st.caption(f"{t('test_split_cap')} {test_pct}%")
    random_seed = st.number_input(t("random_seed"), value=42, min_value=0, max_value=9999)

    st.markdown("---")
    st.markdown(f"### {t('altman_cutoff')}")
    st.markdown(f"""
- 🟢 **Sehat**: Z" > **{ALTMAN_SAFE}**
- 🟡 **Grey Zone**: {ALTMAN_DISTRESS} < Z" ≤ {ALTMAN_SAFE}
- 🔴 **Distress**: Z" ≤ **{ALTMAN_DISTRESS}**
    """)

    mda_res_sb = st.session_state.get("mda_result")
    if mda_res_sb is not None:
        c_low_sb  = mda_res_sb["c_low"]
        c_high_sb = mda_res_sb["c_high"]
        st.markdown(f"### {t('mda_cutoff')}")
        st.markdown(f"""
- 🟢 **Sehat**: Z_MDA > **{c_high_sb:.4f}**
- 🟡 **Grey Zone**: {c_low_sb:.4f} ≤ Z_MDA ≤ {c_high_sb:.4f}
- 🔴 **Distress**: Z_MDA < **{c_low_sb:.4f}**
        """)

    st.markdown("---")
    st.caption(t("app_footer"))


# ═══════════════════════════════════════════════════════════════════════════
# HALAMAN 1: BERANDA & PANDUAN
# ═══════════════════════════════════════════════════════════════════════════
# Halaman awal berisi penjelasan fitur, alur, formula, dan cara pakai aplikasi.

if page == t("page_home"):
    st.markdown("## 🏠 Beranda & Panduan Penggunaan")

    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("""
        <div class="info-box">
        <b>📚 Tentang Aplikasi Ini</b><br>
        Aplikasi ini memprediksi kesulitan keuangan perusahaan properti Indonesia menggunakan
        <b>tiga pendekatan model</b> yang dapat dibandingkan langsung:<br><br>
        1. <b>Altman Z"-Score</b> — model referensi internasional yang sudah dipakai luas<br>
        2. <b>MDA Baru</b> — model yang dioptimalkan khusus untuk data perusahaan properti Indonesia,
           dengan koefisien yang diturunkan secara ilmiah dari data aktual melalui
           <i>Multiple Discriminant Analysis</i><br>
        3. <b>Random Forest</b> — model machine learning sebagai pembanding berbasis data
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 📐 Formula Altman Z\"-Score (Emerging Market)")
        st.markdown("""
        <div class="formula-box">
        <b>Z" = 6.56·X₁ + 3.26·X₂ + 6.72·X₃ + 1.05·X₄</b><br><br>
        X₁ = Working Capital / Total Assets &nbsp;→ Likuiditas operasional<br>
        X₂ = Retained Earnings / Total Assets → Profitabilitas kumulatif<br>
        X₃ = EBIT / Total Assets &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;→ Efisiensi operasional<br>
        X₄ = Book Value Equity / Total Liab → Leverage keuangan
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🔬 Formula MDA Baru (dari data Indonesia)")
        st.markdown("""
        <div class="mda-box">
        <b>Z_MDA = a·X₁ + b·X₂ + c·X₃ + d·X₄</b><br><br>
        Koefisien a, b, c, d diturunkan dari data laporan keuangan perusahaan
        properti Indonesia menggunakan <i>Multiple Discriminant Analysis</i> (MDA).<br>
        Variabel X₁–X₄ sama dengan Altman, hanya bobotnya yang dihitung ulang
        berdasarkan kondisi aktual perusahaan Indonesia.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🚦 Cutoff Altman (Model Original)")
        cutoff_df = pd.DataFrame({
            "Zona": ["🟢 Sehat (Safe Zone)", "🟡 Abu-Abu (Grey Zone)", "🔴 Distress Zone"],
            "Rentang Z\"": [f"Z\" > {ALTMAN_SAFE}", f"{ALTMAN_DISTRESS} < Z\" ≤ {ALTMAN_SAFE}", f"Z\" ≤ {ALTMAN_DISTRESS}"],
            "Interpretasi": [
                "Perusahaan dalam kondisi finansial baik",
                "Perlu pemantauan lebih lanjut",
                "Berpotensi mengalami kebangkrutan"
            ]
        })
        st.dataframe(cutoff_df, use_container_width=True, hide_index=True)

        st.markdown("### ❓ Apa itu MDA (Multiple Discriminant Analysis)?")
        st.markdown("""
        <div class="info-box">
        <b>Penjelasan Sederhana:</b><br>
        Bayangkan kamu ingin memisahkan apel dan jeruk berdasarkan berat, warna, dan tekstur.
        MDA adalah cara matematis untuk menemukan <i>formula terbaik</i> yang memisahkan
        dua kelompok itu (dalam hal ini: perusahaan sehat vs distress) menggunakan data nyata.<br><br>
        Altman sudah menemukan formula seperti ini pada tahun 1968 dengan data perusahaan Amerika.
        Program ini melakukan hal yang sama — tetapi menggunakan data perusahaan properti Indonesia
        kamu sendiri. Hasilnya adalah koefisien yang lebih "cocok" untuk konteks lokal.<br><br>
        <b>Manfaat:</b> Koefisien baru dapat menunjukkan variabel mana yang paling penting
        untuk memprediksi kesulitan keuangan di sektor properti Indonesia.
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("### 🗺️ Alur Penggunaan Aplikasi")
        steps = [
            ("1", "Input & Scraping Data", "Upload file atau scraping Yahoo Finance"),
            ("2", "Pembersihan Data", "Penanganan missing value & outlier (winsorizing)"),
            ("3", "Perhitungan Z\"-Score", "Hitung rasio X1–X4, Z\"-Score Altman & Ground Truth"),
            ("4", "Crosscheck & Verifikasi", "Bandingkan Z-Score program vs file, periksa dampak capping X4"),
            ("5", "MDA — Model Baru", "Cari koefisien baru dari data Indonesia via MDA"),
            ("6", "Evaluasi & Perbandingan", "Bandingkan Altman vs MDA vs Random Forest"),
            ("7", "Random Forest", "Model machine learning sebagai pembanding independen"),
            ("8", "Ringkasan & Laporan", "Laporan ringkas kondisi keuangan per perusahaan"),
            ("9", "Kualitas Data", "Statistik kelengkapan data dan deskriptif variabel"),
            ("10", "Export Data", "Download hasil dalam format Excel/CSV"),
        ]
        for num, title, desc in steps:
            st.markdown(f"""
            <div style="display:flex; align-items:flex-start; margin-bottom:10px;">
              <div style="background:#2d6a9f; color:white; border-radius:50%;
                          width:28px; height:28px; display:flex; align-items:center;
                          justify-content:center; font-weight:bold; flex-shrink:0;
                          margin-right:12px;">{num}</div>
              <div><b>{title}</b><br><small style="color:#555;">{desc}</small></div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### ⚖️ Perbedaan 3 Model")
        st.markdown("""
        <div class="info-box">
        <table style="font-size:0.82rem; width:100%;">
        <tr><th></th><th>Altman</th><th>MDA Baru</th><th>RF</th></tr>
        <tr><td><b>Koefisien</b></td><td>Tetap (1968)</td><td>Dari data kamu</td><td>Berbasis pohon</td></tr>
        <tr><td><b>Cutoff</b></td><td>1.10 / 2.60</td><td>Diturunkan MDA</td><td>Probabilistik</td></tr>
        <tr><td><b>Data</b></td><td>AS, 1968</td><td>Indonesia, 2021–2024</td><td>Indonesia, 2021–2024</td></tr>
        </table>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📋 Kolom yang Dikenali Program")
    col_info = pd.DataFrame({
        "Kolom Internal": [
            "Ticker", "Tahun", "EBIT",
            "Total_Assets (TA)", "Total_Liabilities (TL)", "Current_Assets (CA)",
            "Current_Liabilities (CL)", "Stockholders_Equity (CE)", "Retained_Earnings (RE)",
            "Working_Capital (WC)", "Net_Income (NI)", "CFO",
            "Total_Revenue (TR)", "Total_Debt (TD)", "Interest_Expense (INT)"
        ],
        "Contoh Nama di File": [
            "ticker / kode / kode_saham / emiten",
            "tahun / year / yr / periode / fiscal_year",
            "ebit / laba_operasi / operating_income",
            "TA / total_assets / total_aset / aktiva",
            "TL / total_liabilities / total_kewajiban",
            "CA / current_assets / aset_lancar",
            "CL / current_liabilities / liabilitas_lancar",
            "CE / stockholders_equity / ekuitas / modal",
            "RE / retained_earnings / laba_ditahan / saldo_laba",
            "WC / working_capital / modal_kerja ← atau dihitung CA−CL",
            "NI / net_income / laba_bersih / profit",
            "CFO / operating_cash_flow / arus_kas_operasi",
            "TR / total_revenue / pendapatan / penjualan",
            "TD / total_debt / utang_berbunga ← opsional",
            "INT / interest_expense / beban_bunga ← opsional",
        ],
        "Wajib?": [
            "✅", "✅", "✅", "✅", "✅", "✅",
            "✅", "✅", "✅", "⚠️ atau dari CA−CL", "✅", "✅", "✅",
            "⚪ Opsional", "⚪ Opsional",
        ]
    })
    st.dataframe(col_info, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# HALAMAN 2: INPUT & SCRAPING DATA
# ═══════════════════════════════════════════════════════════════════════════
# Halaman untuk upload file, scraping Yahoo Finance, dan penggabungan data.

elif page == t("page_input"):
    st.markdown("## 📥 Input & Scraping Data Keuangan")

    tab1, tab2, tab3 = st.tabs([
        "📁 Upload File Sendiri",
        "🌐 Scraping Yahoo Finance",
        "🔗 Gabungan (Upload + Scraping)"
    ])

    with tab1:
        st.markdown("### 📁 Upload File Data Keuangan")
        st.markdown("""
        <div class="info-box">
        <b>📌 Upload fleksibel</b> — Program otomatis mendeteksi nama kolom dalam bahasa
        Indonesia maupun Inggris, sheet yang relevan, dan baris header.
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Pilih file Excel (.xlsx / .xls) atau CSV (.csv)",
            type=["xlsx", "xls", "csv"], key="main_upload"
        )

        if uploaded_file:
            try:
                with st.spinner("⏳ Membaca dan memetakan kolom..."):
                    df_up, mapped_cols, unmapped_cols, sheet_used = parse_uploaded_file(uploaded_file)

                st.success(
                    f"✅ File **{uploaded_file.name}** berhasil dimuat! "
                    f"**{len(df_up)} baris** × **{len(df_up.columns)} kolom** "
                    f"{'(sheet: ' + sheet_used + ')' if sheet_used != 'CSV' else ''}"
                )

                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown(f"**✅ {len(mapped_cols)} kolom berhasil dipetakan:**")
                    st.dataframe(pd.DataFrame(mapped_cols, columns=["Nama di File", "Nama Internal"]),
                                 use_container_width=True, hide_index=True, height=280)
                with col_r:
                    if unmapped_cols:
                        st.markdown(f"**⚪ {len(unmapped_cols)} kolom tidak dikenali:**")
                        st.dataframe(pd.DataFrame(unmapped_cols, columns=["Kolom Tidak Dikenali"]),
                                     use_container_width=True, hide_index=True, height=280)
                    else:
                        st.markdown('<div class="success-box">✅ Semua kolom berhasil dipetakan!</div>',
                                    unsafe_allow_html=True)

                required_for_zscore = ["Total_Assets", "Total_Liabilities",
                                       "Stockholders_Equity", "Retained_Earnings", "EBIT"]
                wc_available = ("Working_Capital" in df_up.columns or
                                ("Current_Assets" in df_up.columns and "Current_Liabilities" in df_up.columns))
                missing_z = [c for c in required_for_zscore if c not in df_up.columns]
                if not wc_available: missing_z.append("Working_Capital (atau CA & CL)")
                if missing_z:
                    st.warning(f"⚠️ Kolom berikut tidak ditemukan: **{', '.join(missing_z)}**")
                else:
                    st.markdown('<div class="success-box">✅ Semua komponen Z"-Score tersedia!</div>',
                                unsafe_allow_html=True)

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Baris", len(df_up))
                c2.metric("Jumlah Ticker", df_up["Ticker"].nunique() if "Ticker" in df_up.columns else "-")
                if "Tahun" in df_up.columns:
                    yrs = sorted(df_up["Tahun"].dropna().unique().astype(int))
                    c3.metric("Tahun", f"{min(yrs)}–{max(yrs)}" if yrs else "-")

                st.markdown("#### 👁️ Preview Data (10 baris pertama)")
                st.dataframe(df_up.head(10), use_container_width=True)
                st.session_state["df_upload"] = df_up.copy()

                if st.button(t("btn_use_data"), type="primary", key="use_upload"):
                    st.session_state["df_final"] = df_up.copy()
                    st.success("✅ Data upload berhasil disimpan! Lanjut ke Pembersihan Data.")

            except Exception as e:
                st.error(f"❌ Gagal membaca file: {e}")
                with st.expander("🔍 Detail error"):
                    st.code(traceback.format_exc())

    with tab2:
        st.markdown("### 🌐 Scraping Data dari Yahoo Finance")
        st.markdown("""
        <div class="info-box">
        Masukkan kode ticker saham BEI (format <code>KODE.JK</code>).
        Scraping mengambil data laporan keuangan tahunan 2021–2024.
        </div>
        """, unsafe_allow_html=True)

        input_method = st.radio("Metode Input Ticker:",
                                ["✏️ Input Manual", "📄 Upload File Daftar Ticker"], horizontal=True)

        # tickers_to_scrape disimpan di session_state agar tidak reset saat re-render
        if "tickers_to_scrape" not in st.session_state:
            st.session_state["tickers_to_scrape"] = []

        if input_method == "✏️ Input Manual":
            ticker_input = st.text_area("Masukkan kode ticker (satu per baris):",
                                        height=120, placeholder="BSDE.JK\nSMRA.JK\nCTRA.JK")
            if ticker_input.strip():
                st.session_state["tickers_to_scrape"] = [
                    (t_.strip().upper(), t_.strip().upper())
                    for t_ in ticker_input.strip().split("\n") if t_.strip()
                ]
            if st.checkbox("Gunakan daftar default (92 emiten properti BEI)"):
                st.session_state["tickers_to_scrape"] = DEFAULT_TICKERS
        else:
            ticker_file = st.file_uploader("Upload file daftar ticker", type=["xlsx","xls","csv"],
                                           key="ticker_upload")
            if ticker_file:
                try:
                    df_tk = pd.read_csv(ticker_file) if ticker_file.name.endswith(".csv") else pd.read_excel(ticker_file)
                    df_tk.columns = [c.strip() for c in df_tk.columns]
                    # Coba kolom "Kode" (format Daftar_Kode_Saham.xlsx) atau "Ticker"
                    ticker_col = None
                    for col_candidate in ["Kode", "Ticker", "ticker", "kode", "TICKER", "KODE"]:
                        if col_candidate in df_tk.columns:
                            ticker_col = col_candidate
                            break
                    if ticker_col:
                        name_col = None
                        for nc_candidate in ["Nama Perusahaan", "Nama_Perusahaan", "nama", "Name", "NAMA"]:
                            if nc_candidate in df_tk.columns:
                                name_col = nc_candidate
                                break
                        if name_col:
                            st.session_state["tickers_to_scrape"] = list(zip(df_tk[ticker_col], df_tk[name_col]))
                        else:
                            st.session_state["tickers_to_scrape"] = [(t, t) for t in df_tk[ticker_col]]
                        st.success(f"✅ {len(st.session_state['tickers_to_scrape'])} ticker dimuat dari kolom '{ticker_col}'.")
                    else:
                        st.error(f"❌ Kolom ticker tidak ditemukan. Kolom tersedia: {list(df_tk.columns)}")
                except Exception as e:
                    st.error(f"❌ Gagal membaca file: {e}")

        tickers_to_scrape = st.session_state.get("tickers_to_scrape", [])
        selected_years = st.multiselect("Pilih Tahun Scraping:", YEARS, default=YEARS)
        if tickers_to_scrape:
            st.info(f"📋 **{len(tickers_to_scrape)}** ticker siap di-scraping untuk tahun: {selected_years}")
        else:
            st.warning("⚠️ Belum ada ticker. Masukkan manual, centang default, atau upload file daftar ticker.")

        if st.button(t("btn_scrape"), type="primary", disabled=not tickers_to_scrape):
            all_rows = []
            log_msgs = []
            prog_bar = st.progress(0)
            status   = st.empty()

            for i, item in enumerate(tickers_to_scrape):
                ticker_code  = item[0] if isinstance(item, (tuple, list)) else item
                company_name = item[1] if isinstance(item, (tuple, list)) and len(item) > 1 else ticker_code
                status.markdown(f"⏳ Scraping **{ticker_code}** ({i+1}/{len(tickers_to_scrape)})")

                raw_data   = fetch_annual_financials(ticker_code, selected_years)
                success_yrs = []
                fail_yrs    = []
                fail_reasons = {}

                # Cek error level ticker (gagal total)
                if "_error" in raw_data and not any(isinstance(k, int) for k in raw_data):
                    fail_yrs = selected_years
                    fail_reasons["_all"] = raw_data["_error"]
                else:
                    for yr in selected_years:
                        yr_data = raw_data.get(yr, {})
                        if not yr_data or "_error" in yr_data:
                            fail_yrs.append(yr)
                            fail_reasons[yr] = yr_data.get("_error", "Data kosong") if yr_data else "Tidak ada respons"
                            continue
                        ratios = build_ratios_from_raw(yr_data)
                        row = {"Ticker": ticker_code, "Nama_Perusahaan": company_name, "Tahun": yr,
                               **yr_data, **{k: v for k, v in ratios.items() if k not in yr_data}}
                        all_rows.append(row)
                        success_yrs.append(yr)

                if success_yrs:
                    src_flags = set(raw_data.get(yr, {}).get("Data_Source", "annual") for yr in success_yrs)
                    src_note = " [⚠️ sebagian quarterly]" if "quarterly_fallback" in src_flags else ""
                    log_msgs.append(f"✅ {ticker_code}: {success_yrs}{src_note}")
                if fail_yrs:
                    reasons = "; ".join(str(fail_reasons.get(yr, fail_reasons.get("_all", "?"))) for yr in fail_yrs)
                    log_msgs.append(f"⚠️ {ticker_code}: gagal {fail_yrs} — {reasons[:120]}")
                prog_bar.progress((i+1) / len(tickers_to_scrape))
                time.sleep(1.5)

            status.markdown("✅ Scraping selesai!")
            st.session_state["scraping_log"] = log_msgs

            if all_rows:
                df_scraped = pd.DataFrame(all_rows)
                st.session_state["df_scraped"] = df_scraped
                quarterly_count = (df_scraped.get("Data_Source", pd.Series()) == "quarterly_fallback").sum() if "Data_Source" in df_scraped.columns else 0
                st.success(f"🎉 {len(df_scraped)} baris dari {df_scraped['Ticker'].nunique()} perusahaan berhasil di-scraping.")
                if quarterly_count > 0:
                    st.warning(f"⚠️ {quarterly_count} baris menggunakan data kuartalan (quarterly_fallback) karena data tahunan tidak tersedia. Cek kolom 'Data_Source' di export.")
                st.dataframe(df_scraped.head(10), use_container_width=True)
            else:
                n_fail = len([m for m in log_msgs if m.startswith("⚠️")])
                st.error(f"❌ Tidak ada data yang berhasil di-scraping. {n_fail} ticker gagal — lihat log di bawah untuk detail.")

            with st.expander("📋 Log Scraping"):
                for msg in log_msgs: st.text(msg)

        # Tombol gunakan data scraping — di luar blok button agar tetap muncul
        df_sc_ready = st.session_state.get("df_scraped")
        if df_sc_ready is not None:
            st.markdown("---")
            col_btn1, col_btn2 = st.columns([1, 3])
            with col_btn1:
                if st.button("✅ Gunakan Data Scraping", type="primary", key="use_scraped_persistent"):
                    st.session_state["df_final"] = df_sc_ready.copy()
                    st.session_state["scraping_confirmed"] = True
                    st.success("✅ Data scraping disimpan sebagai data utama!")
            with col_btn2:
                if st.session_state.get("scraping_confirmed"):
                    st.info(f"ℹ️ Data scraping ({len(df_sc_ready)} baris) sudah aktif sebagai data utama.")

    with tab3:
        st.markdown("### 🔗 Gabungan: Upload + Scraping")
        df_up_t3 = st.session_state.get("df_upload")
        df_sc_t3 = st.session_state.get("df_scraped")

        if df_up_t3 is None or df_sc_t3 is None:
            st.warning("⚠️ Upload file dan lakukan scraping terlebih dahulu di tab masing-masing.")
        else:
            st.info(f"Upload: {len(df_up_t3)} baris | Scraping: {len(df_sc_t3)} baris")
            merge_strategy = st.radio("Strategi penggabungan:",
                                      ["Prioritas Upload (scraping tambah data yang tidak ada)",
                                       "Prioritas Scraping (upload tambah data yang tidak ada)",
                                       "Gabung semua (duplikat mungkin ada)"])
            if st.button(t("btn_merge"), type="primary"):
                if "Gabung semua" in merge_strategy:
                    df_merged = pd.concat([df_up_t3, df_sc_t3], ignore_index=True)
                else:
                    primary = df_up_t3 if "Upload" in merge_strategy else df_sc_t3
                    secondary = df_sc_t3 if "Upload" in merge_strategy else df_up_t3
                    if "Ticker" in primary.columns and "Tahun" in primary.columns:
                        existing_keys = set(zip(primary["Ticker"], primary["Tahun"]))
                        new_rows = secondary[
                            ~secondary.apply(lambda r: (r.get("Ticker"), r.get("Tahun")) in existing_keys, axis=1)
                        ]
                        df_merged = pd.concat([primary, new_rows], ignore_index=True)
                    else:
                        df_merged = pd.concat([primary, secondary], ignore_index=True)

                st.session_state["df_final"] = df_merged.copy()
                st.success(f"✅ Data digabungkan: {len(df_merged)} baris.")
                st.dataframe(df_merged.head(10), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# HALAMAN 3: PEMBERSIHAN DATA
# ═══════════════════════════════════════════════════════════════════════════
# Halaman pembersihan, penanganan missing data, outlier, dan duplikat.

elif page == t("page_clean"):
    st.markdown("## 🧹 Pembersihan & Penanganan Data")

    if st.session_state["df_final"] is None:
        st.warning("⚠️ Belum ada data utama. Silakan input data terlebih dahulu.")
        st.stop()

    df = st.session_state["df_final"].copy()
    st.markdown(f"**Data aktif:** {len(df)} baris × {len(df.columns)} kolom")

    st.markdown("### 1️⃣ Analisis Missing Value")
    missing_df = pd.DataFrame({
        "Kolom": df.columns,
        "Jumlah Kosong": df.isnull().sum().values,
        "% Kosong": (df.isnull().sum().values / len(df) * 100).round(1),
        "Tipe Data": df.dtypes.values.astype(str)
    })
    missing_df = missing_df[missing_df["Jumlah Kosong"] > 0].sort_values("% Kosong", ascending=False)

    if missing_df.empty:
        st.success("✅ Tidak ada missing value!")
    else:
        st.dataframe(missing_df, use_container_width=True, hide_index=True)

    st.markdown("### 2️⃣ Strategi Penanganan Missing Value")
    fill_strategy = st.selectbox("Pilih strategi:", [
        "Biarkan NaN (direkomendasikan)",
        "Isi dengan 0 (untuk Interest_Expense, Inventory)",
        "Isi dengan median per ticker",
        "Isi dengan median per tahun",
    ])

    df_clean = df.copy()
    if "Isi dengan 0" in fill_strategy:
        for col in ["Interest_Expense", "Total_Debt", "Inventory"]:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(0)
        st.success("✅ Kolom Interest_Expense, Total_Debt, Inventory diisi 0.")
    elif "median per ticker" in fill_strategy:
        num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        df_clean[num_cols] = df_clean.groupby("Ticker")[num_cols].transform(lambda x: x.fillna(x.median()))
        st.success("✅ Missing value diisi dengan median per ticker.")
    elif "median per tahun" in fill_strategy:
        num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        df_clean[num_cols] = df_clean.groupby("Tahun")[num_cols].transform(lambda x: x.fillna(x.median()))
        st.success("✅ Missing value diisi dengan median per tahun.")

    st.markdown("### 3️⃣ Penanganan Outlier (Winsorizing / Capping)")
    st.markdown("""
    <div class="info-box">
    <b>Apa itu Winsorizing?</b><br>
    Winsorizing adalah metode menangani nilai ekstrem (outlier) bukan dengan
    menghapus baris, melainkan dengan "membatasi" nilai agar tidak melebihi batas
    maksimum/minimum yang masih masuk akal secara ekonomi.
    Contoh: rasio CA/CL lebih dari 10 tidak menambah informasi berarti, jadi dibatasi di 10.
    </div>
    """, unsafe_allow_html=True)

    outlier_rules_df = pd.DataFrame([
        {"Variabel": k,
         "Batas Bawah": str(v[0]) if v[0] is not None else "—",
         "Batas Atas": str(v[1]) if v[1] is not None else "—"}
        for k, v in OUTLIER_RULES.items()
    ])
    st.dataframe(outlier_rules_df, use_container_width=True, hide_index=True)

    apply_outlier = st.checkbox("✅ Terapkan Winsorizing Outlier", value=True)
    if apply_outlier:
        df_clean = apply_outlier_cap(df_clean)
        st.success("✅ Winsorizing diterapkan.")

    st.markdown("### 4️⃣ Pengecekan Duplikat")
    if "Ticker" in df_clean.columns and "Tahun" in df_clean.columns:
        dupes = df_clean.duplicated(subset=["Ticker", "Tahun"]).sum()
        if dupes > 0:
            st.warning(f"⚠️ Ditemukan {dupes} baris duplikat (Ticker + Tahun sama).")
            if st.checkbox("Hapus duplikat (pertahankan baris pertama)"):
                df_clean = df_clean.drop_duplicates(subset=["Ticker","Tahun"], keep="first")
                st.success("✅ Duplikat dihapus.")
        else:
            st.success("✅ Tidak ada duplikat.")

    st.markdown("### 5️⃣ Statistik Deskriptif")
    num_cols_desc = [c for c in ["X1_WC_TA","X2_RE_TA","X3_EBIT_TA","X4_BVE_TL",
                                  "NI_TA","EBIT_TA","CFO_TA","TL_TA","Z_Score"] if c in df_clean.columns]
    if num_cols_desc:
        st.dataframe(df_clean[num_cols_desc].describe().round(4).T, use_container_width=True)

    if st.button("💾 Simpan Data yang Sudah Dibersihkan", type="primary"):
        st.session_state["df_final"] = df_clean.copy()
        st.success(f"✅ Data bersih disimpan: {len(df_clean)} baris.")


# ═══════════════════════════════════════════════════════════════════════════
# HALAMAN 4: PERHITUNGAN Z"-SCORE & GROUND TRUTH
# ═══════════════════════════════════════════════════════════════════════════
# Halaman inti untuk menghitung Z"-Score Altman, klasifikasi, dan ground truth.

elif page == t("page_zscore"):
    st.markdown("## 📐 Perhitungan Altman Z\"-Score & Ground Truth")

    if st.session_state["df_final"] is None:
        st.warning("⚠️ Belum ada data. Silakan input data terlebih dahulu.")
        st.stop()

    df = st.session_state["df_final"].copy()

    # ── Hitung X1–X4 ──────────────────────────────────────────────────────────
    st.markdown("### Langkah 1: Hitung Komponen X1–X4")
    st.markdown("""
    <div class="formula-box">
    X₁ = Working Capital / Total Assets<br>
    X₂ = Retained Earnings / Total Assets<br>
    X₃ = EBIT / Total Assets<br>
    X₄ = Book Value of Equity / Total Liabilities  <i>(dibatasi maksimum 3.0)</i>
    </div>
    """, unsafe_allow_html=True)

    ta_s  = pd.to_numeric(df.get("Total_Assets"),        errors="coerce")
    tl_s  = pd.to_numeric(df.get("Total_Liabilities"),   errors="coerce")
    re_s  = pd.to_numeric(df.get("Retained_Earnings"),   errors="coerce")
    eb_s  = pd.to_numeric(df.get("EBIT"),                errors="coerce")
    ce_s  = pd.to_numeric(df.get("Stockholders_Equity"), errors="coerce")
    int_s = pd.to_numeric(df.get("Interest_Expense", pd.Series(0, index=df.index)), errors="coerce").fillna(0)

    if "Working_Capital" in df.columns:
        wc_s = pd.to_numeric(df["Working_Capital"], errors="coerce")
    elif "Current_Assets" in df.columns and "Current_Liabilities" in df.columns:
        wc_s = pd.to_numeric(df["Current_Assets"], errors="coerce") - pd.to_numeric(df["Current_Liabilities"], errors="coerce")
        df["Working_Capital"] = wc_s
    else:
        wc_s = pd.Series(np.nan, index=df.index)

    df["X1_WC_TA"]   = (wc_s / ta_s).clip(-2, 2)
    df["X2_RE_TA"]   = re_s  / ta_s
    df["X3_EBIT_TA"] = eb_s  / ta_s
    df["X4_BVE_TL"]  = (ce_s / tl_s).clip(upper=X4_CAP)

    df["TIE_CALC"] = np.where(int_s == 0, np.nan, eb_s / int_s.replace(0, np.nan))

    # Rasio tambahan
    ni_s  = pd.to_numeric(df.get("Net_Income", pd.Series(np.nan, index=df.index)), errors="coerce")
    cfo_s = pd.to_numeric(df.get("CFO",        pd.Series(np.nan, index=df.index)), errors="coerce")
    df["NI_TA"]  = ni_s  / ta_s
    df["CFO_TA"] = cfo_s / ta_s
    df["TL_TA"]  = tl_s  / ta_s

    # ── Hitung Z"-Score ────────────────────────────────────────────────────────
    st.markdown("### Langkah 2: Hitung Z\"-Score Altman")
    df["Z_Score"] = df.apply(compute_zscore, axis=1)
    df["Klasifikasi_Altman"] = df["Z_Score"].apply(classify_altman)

    valid = df["Z_Score"].notna().sum()
    st.success(f"✅ Z\"-Score berhasil dihitung untuk **{valid} dari {len(df)} baris**.")

    # ── Ground Truth ───────────────────────────────────────────────────────────
    st.markdown("### Langkah 3: Tentukan Ground Truth (Kondisi Aktual)")
    st.markdown("""
    <div class="info-box">
    <b>Apa itu Ground Truth?</b><br>
    Ground Truth adalah label "kebenaran" — apakah suatu perusahaan benar-benar
    mengalami kesulitan keuangan atau tidak, berdasarkan kondisi keuangan nyatanya
    (bukan dari prediksi model).<br><br>
    <b>Kriteria Distress</b> (perusahaan dinyatakan distress jika memenuhi ≥ 2 dari 4 kriteria):<br>
    <b>K1</b>: Net Income negatif 2 tahun berturut-turut per perusahaan<br>
    <b>K2</b>: CFO (Arus Kas Operasi) &lt; 0<br>
    <b>K3</b>: TIE = EBIT/Beban Bunga &lt; 1 <i>(hanya dihitung jika ada beban bunga)</i><br>
    <b>K4</b>: Ekuitas (Stockholders' Equity) &lt; 0
    </div>
    """, unsafe_allow_html=True)

    df = compute_ground_truth(df)
    st.session_state["df_final"] = df.copy()

    # ── Ringkasan ──────────────────────────────────────────────────────────────
    st.markdown("### 📊 Ringkasan Hasil")

    n_total    = len(df)
    n_sehat    = (df["Klasifikasi_Altman"] == "Sehat").sum()
    n_grey     = (df["Klasifikasi_Altman"] == "Grey Zone").sum()
    n_distress = (df["Klasifikasi_Altman"] == "Distress").sum()
    n_gt_dist  = (df["Ground_Truth"] == 1).sum()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🟢 Sehat (Altman)",    n_sehat,    f"{n_sehat/n_total*100:.1f}%")
    col2.metric("🟡 Grey Zone (Altman)", n_grey,    f"{n_grey/n_total*100:.1f}%")
    col3.metric("🔴 Distress (Altman)", n_distress, f"{n_distress/n_total*100:.1f}%")
    col4.metric("🔴 GT Distress Aktual", n_gt_dist, f"{n_gt_dist/n_total*100:.1f}%")

    # ── Distribusi ─────────────────────────────────────────────────────────────
    st.markdown("### 📈 Distribusi Z\"-Score")
    z_valid = df[df["Z_Score"].notna()]
    fig_dist = go.Figure()
    for zona, color in [("Sehat","#27ae60"),("Grey Zone","#f39c12"),("Distress","#e74c3c")]:
        subset = z_valid[z_valid["Klasifikasi_Altman"] == zona]
        fig_dist.add_trace(go.Histogram(x=subset["Z_Score"], nbinsx=30,
                                        name=zona, marker_color=color, opacity=0.7))
    fig_dist.add_vline(x=ALTMAN_SAFE,     line_dash="dash", line_color="green",
                       annotation_text=f"Sehat ({ALTMAN_SAFE})")
    fig_dist.add_vline(x=ALTMAN_DISTRESS, line_dash="dash", line_color="red",
                       annotation_text=f"Distress ({ALTMAN_DISTRESS})")
    fig_dist.update_layout(barmode="overlay", title="Distribusi Z\"-Score",
                           xaxis_title="Z\"-Score", yaxis_title="Frekuensi", height=360)
    st.plotly_chart(fig_dist, use_container_width=True)

    # ── Tren per Tahun ─────────────────────────────────────────────────────────
    if "Tahun" in df.columns:
        st.markdown("### 📅 Tren Z\"-Score per Tahun")
        trend_df = z_valid.groupby("Tahun").agg(
            Z_Mean=("Z_Score","mean"), Z_Median=("Z_Score","median"),
            N_Sehat=("Klasifikasi_Altman", lambda x: (x=="Sehat").sum()),
            N_Grey=("Klasifikasi_Altman",  lambda x: (x=="Grey Zone").sum()),
            N_Dist=("Klasifikasi_Altman",  lambda x: (x=="Distress").sum()),
        ).reset_index()

        fig_trend = make_subplots(rows=1, cols=2,
                                  subplot_titles=["Rata-Rata Z\"-Score per Tahun", "Distribusi Klasifikasi"])
        fig_trend.add_trace(go.Scatter(x=trend_df["Tahun"], y=trend_df["Z_Mean"],
                                       mode="lines+markers", name="Mean Z\"",
                                       line=dict(color="#2d6a9f", width=2)), row=1, col=1)
        fig_trend.add_trace(go.Scatter(x=trend_df["Tahun"], y=trend_df["Z_Median"],
                                       mode="lines+markers", name="Median Z\"",
                                       line=dict(color="#e74c3c", dash="dash")), row=1, col=1)
        fig_trend.add_hline(y=ALTMAN_SAFE,     line_dash="dot", line_color="green",  row=1, col=1)
        fig_trend.add_hline(y=ALTMAN_DISTRESS, line_dash="dot", line_color="red",    row=1, col=1)
        fig_trend.add_trace(go.Bar(x=trend_df["Tahun"], y=trend_df["N_Sehat"], name="Sehat",
                                   marker_color="#27ae60"), row=1, col=2)
        fig_trend.add_trace(go.Bar(x=trend_df["Tahun"], y=trend_df["N_Grey"], name="Grey",
                                   marker_color="#f39c12"), row=1, col=2)
        fig_trend.add_trace(go.Bar(x=trend_df["Tahun"], y=trend_df["N_Dist"], name="Distress",
                                   marker_color="#e74c3c"), row=1, col=2)
        fig_trend.update_layout(barmode="stack", height=380, showlegend=True)
        st.plotly_chart(fig_trend, use_container_width=True)

    # ── Tabel Kriteria Ground Truth ────────────────────────────────────────────
    st.markdown("### 📋 Detail Kriteria Ground Truth per Perusahaan")
    gt_cols = [c for c in ["Ticker","Nama_Perusahaan","Tahun","Z_Score","Klasifikasi_Altman",
                            "K1_NI_2y","K2_CFO_neg","K3_TIE_lt1","K4_EQ_neg",
                            "Kriteria_Distress","Kondisi_Aktual"] if c in df.columns]
    df_gt_disp = df[gt_cols].round(4)

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        f_yr  = st.multiselect("Filter Tahun:", sorted(df["Tahun"].unique()) if "Tahun" in df.columns else [], key="fy_zs")
    with col_f2:
        f_gt  = st.multiselect("Filter Kondisi:", ["Non-Distress","Distress"], key="fg_zs")

    df_gt_f = df_gt_disp.copy()
    if f_yr: df_gt_f = df_gt_f[df_gt_f["Tahun"].isin(f_yr)]
    if f_gt and "Kondisi_Aktual" in df_gt_f.columns:
        df_gt_f = df_gt_f[df_gt_f["Kondisi_Aktual"].isin(f_gt)]

    st.dataframe(df_gt_f, use_container_width=True, height=400)
    st.caption(f"Menampilkan {len(df_gt_f)} dari {len(df)} baris")
    st.session_state["df_final"] = df.copy()



# ═════════════════─────────────────────────────────────────────────────────
# HALAMAN 5: CROSSCHECK & VERIFIKASI
# ═══════════════════════════════════════════════════════════════════════════
# Halaman untuk membandingkan Z"-Score program dengan Z"-Score di file upload.

elif page == t("page_crosscheck"):
    st.markdown("## 🔎 Crosscheck & Verifikasi Z\"-Score")

    st.markdown("""
    <div class="info-box">
    <b>Tujuan Halaman Ini:</b><br>
    Halaman Crosscheck membandingkan Z"-Score yang <b>dihitung program</b> (dengan capping X4 ≤ 3.0
    dan winsorizing) dengan Z"-Score yang ada di <b>file upload</b> (jika tersedia).
    Perbedaan antar keduanya bisa muncul karena:<br>
    1. <b>Capping X4</b> — program membatasi X4 = BVE/TL maksimum 3.0 untuk menghindari outlier ekstrem<br>
    2. <b>Winsorizing</b> — program menerapkan batas atas/bawah pada variabel rasio tertentu<br>
    3. <b>Perbedaan sumber data</b> — nilai keuangan mentah vs yang sudah diolah<br><br>
    Ground truth yang digunakan dalam pelatihan model adalah yang <b>dihitung program</b>,
    bukan dari kolom Distress di file upload.
    </div>
    """, unsafe_allow_html=True)

    df = st.session_state.get("df_final")
    if df is None:
        st.warning("⚠️ Belum ada data. Jalankan halaman Input & Scraping Data terlebih dahulu.")
        st.stop()
    if "Z_Score" not in df.columns:
        st.warning("⚠️ Z\"-Score belum dihitung. Jalankan halaman Perhitungan Z\"-Score terlebih dahulu.")
        st.stop()

    # ── Deteksi kolom dari file ────────────────────────────────────────────────
    has_zscore_file = "Z_Score_File" in df.columns
    has_distress_file = "Distress_File" in df.columns

    tab_cc1, tab_cc2, tab_cc3 = st.tabs([
        "📊 Ringkasan Perbedaan",
        "📈 Visualisasi Perbandingan",
        "📋 Tabel Detail",
    ])

    # ── TAB 1: RINGKASAN ───────────────────────────────────────────────────────
    with tab_cc1:
        st.markdown("### 📊 Ringkasan Status Z\"-Score")

        n_total = len(df)
        n_zscore_valid = df["Z_Score"].notna().sum()
        n_capped = 0

        # Cek apakah X4 di-cap — bandingkan CE/TL mentah vs X4_BVE_TL
        if "Stockholders_Equity" in df.columns and "Total_Liabilities" in df.columns:
            ce_raw = pd.to_numeric(df["Stockholders_Equity"], errors="coerce")
            tl_raw = pd.to_numeric(df["Total_Liabilities"], errors="coerce")
            x4_raw = ce_raw / tl_raw.replace(0, np.nan)
            x4_capped = pd.to_numeric(df.get("X4_BVE_TL"), errors="coerce") if "X4_BVE_TL" in df.columns else pd.Series(np.nan, index=df.index)
            x4_capped = pd.to_numeric(x4_capped, errors="coerce")
            mask_capped = (x4_raw.notna() & x4_capped.notna() & (x4_raw.round(4) != x4_capped.round(4)))
            n_capped = int(mask_capped.sum())
        else:
            x4_raw = pd.Series(np.nan, index=df.index)
            mask_capped = pd.Series(False, index=df.index)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Baris Data", n_total)
        c2.metric("Z\"-Score Valid (Program)", n_zscore_valid)
        c3.metric("Baris Terpengaruh Capping X4", n_capped,
                  help="Baris di mana X4 original > 3.0 dan telah dibatasi ke 3.0")
        c4.metric("Z\"-Score dari File", "✅ Ada" if has_zscore_file else "—  Tidak Ada")

        st.markdown("---")
        st.markdown("### 📌 Penjelasan Perbedaan Z\"-Score")

        st.markdown("""
        <div class="warning-box">
        <b>⚠️ Mengapa Z"-Score program bisa berbeda dari perhitungan manual?</b><br><br>
        <b>1. Capping X4 (BVE/TL ≤ 3.0)</b><br>
        X4 yang sangat besar (misal perusahaan dengan ekuitas jauh lebih besar dari utang)
        dapat mengacaukan model. Program membatasi X4 maksimum 3.0 agar distribusi lebih stabil.<br><br>
        <b>2. Winsorizing variabel rasio</b><br>
        Program menerapkan batas bawah/atas pada beberapa rasio (WC/TA dibatasi −2 s.d. 2, dsb.)
        sesuai aturan winsorizing yang diterapkan di halaman Pembersihan Data.<br><br>
        <b>3. Ground Truth dari Program</b><br>
        Ground truth (label Distress/Non-Distress) yang digunakan untuk evaluasi model
        adalah yang dihitung program berdasarkan 4 kriteria finansial —
        <i>bukan</i> dari kolom Distress di file upload.
        </div>
        """, unsafe_allow_html=True)

        if n_capped > 0:
            st.markdown(f"""
            <div class="success-box">
            ✅ Ditemukan <b>{n_capped} baris</b> di mana X4 original > 3.0 dan telah di-cap menjadi 3.0.
            Ini akan menghasilkan Z"-Score program yang <b>lebih rendah</b> dari perhitungan manual
            untuk baris-baris tersebut.
            </div>
            """, unsafe_allow_html=True)

            # Tampilkan baris yang terdampak capping
            if "Ticker" in df.columns:
                cols_show = [c for c in ["Ticker","Tahun","Stockholders_Equity","Total_Liabilities"] if c in df.columns]
                df_capped_show = df[mask_capped][cols_show].copy()
                df_capped_show["X4_Original"]    = x4_raw[mask_capped].round(4)
                df_capped_show["X4_Setelah_Cap"] = X4_CAP
                df_capped_show["Selisih_X4"] = (x4_raw[mask_capped] - X4_CAP).round(4)
                st.markdown("#### Baris yang Terpengaruh Capping X4:")
                st.dataframe(df_capped_show, use_container_width=True, hide_index=True)

        # Perbandingan Ground Truth file vs program (jika ada)
        if has_distress_file and "Ground_Truth" in df.columns:
            st.markdown("---")
            st.markdown("### ⚖️ Perbandingan Ground Truth: File vs Program")
            df_gt_comp = df.copy()
            df_gt_comp["GT_File"]    = pd.to_numeric(df_gt_comp["Distress_File"], errors="coerce")
            df_gt_comp["GT_Program"] = df_gt_comp["Ground_Truth"]
            df_gt_comp["Cocok?"]     = (df_gt_comp["GT_File"] == df_gt_comp["GT_Program"])

            n_match    = int(df_gt_comp["Cocok?"].sum())
            n_mismatch = len(df_gt_comp) - n_match
            pct_match  = n_match / len(df_gt_comp) * 100 if len(df_gt_comp) > 0 else 0

            ca, cb, cc = st.columns(3)
            ca.metric("GT Cocok", n_match, f"{pct_match:.1f}%")
            cb.metric("GT Tidak Cocok", n_mismatch, f"{100-pct_match:.1f}%")
            cc.metric("GT Distress (Program)", int(df_gt_comp["GT_Program"].sum()))

            st.markdown("""
            <div class="info-box">
            <b>Catatan:</b> Ground truth yang digunakan dalam pelatihan dan evaluasi model
            adalah yang dihitung oleh program (kolom <code>GT_Program</code>),
            bukan yang ada di file upload. Ini memastikan konsistensi metodologi.
            </div>
            """, unsafe_allow_html=True)

            df_mismatch = df_gt_comp[~df_gt_comp["Cocok?"]]
            if len(df_mismatch) > 0:
                cols_mis = [c for c in ["Ticker","Tahun","GT_File","GT_Program",
                                        "K1_NI_2y","K2_CFO_neg","K3_TIE_lt1","K4_EQ_neg",
                                        "Kriteria_Distress"] if c in df_mismatch.columns]
                st.markdown(f"#### {len(df_mismatch)} Baris dengan GT Berbeda:")
                st.dataframe(df_mismatch[cols_mis], use_container_width=True, hide_index=True)

    # ── TAB 2: VISUALISASI ─────────────────────────────────────────────────────
    with tab_cc2:
        st.markdown("### 📈 Visualisasi Perbandingan Z\"-Score")

        if has_zscore_file:
            df_comp = df.copy()
            df_comp["Z_File"]    = pd.to_numeric(df_comp["Z_Score_File"], errors="coerce")
            df_comp["Z_Program"] = df_comp["Z_Score"]
            df_valid = df_comp.dropna(subset=["Z_File","Z_Program"])

            if len(df_valid) > 0:
                df_valid["Selisih"] = (df_valid["Z_Program"] - df_valid["Z_File"]).round(4)
                df_valid["Terdampak_Cap"] = mask_capped.reindex(df_valid.index, fill_value=False)

                # Scatter plot
                fig_sc = px.scatter(
                    df_valid,
                    x="Z_File", y="Z_Program",
                    color="Terdampak_Cap",
                    hover_data=[c for c in ["Ticker","Tahun","Selisih"] if c in df_valid.columns],
                    title="Scatter: Z\"-Score File vs Program",
                    labels={"Z_File": "Z\"-Score dari File Upload",
                            "Z_Program": "Z\"-Score Dihitung Program",
                            "Terdampak_Cap": "Terpengaruh Capping X4"},
                    color_discrete_map={True: "#e74c3c", False: "#2d6a9f"},
                )
                # Garis diagonal sempurna
                z_min = min(df_valid["Z_File"].min(), df_valid["Z_Program"].min())
                z_max = max(df_valid["Z_File"].max(), df_valid["Z_Program"].max())
                fig_sc.add_trace(go.Scatter(x=[z_min, z_max], y=[z_min, z_max],
                                            mode="lines", name="Garis Sempurna (y=x)",
                                            line=dict(color="gray", dash="dash")))
                fig_sc.update_layout(height=480)
                st.plotly_chart(fig_sc, use_container_width=True)

                # Histogram selisih
                fig_diff = px.histogram(df_valid, x="Selisih", nbins=30,
                                        title="Distribusi Selisih (Z_Program − Z_File)",
                                        color_discrete_sequence=["#2d6a9f"])
                fig_diff.add_vline(x=0, line_dash="dash", line_color="red",
                                   annotation_text="Tidak ada selisih")
                fig_diff.update_layout(height=320)
                st.plotly_chart(fig_diff, use_container_width=True)

                # Statistik selisih
                st.markdown("#### Statistik Selisih Z\"-Score (Program − File):")
                stats_sel = df_valid["Selisih"].describe().round(4)
                st.dataframe(stats_sel.to_frame("Nilai"), use_container_width=True)
            else:
                st.info("ℹ️ Tidak ada baris yang memiliki Z\"-Score valid di kedua sumber.")
        else:
            st.info("""
            ℹ️ File upload tidak memiliki kolom Z"-Score (kolom bernama `Z"`, `Z_Score`, atau `zscore`).

            Visualisasi perbandingan hanya tersedia jika file upload sudah mencantumkan
            Z"-Score hasil perhitungan manual.

            Untuk membuat perbandingan, pastikan file upload Anda memiliki kolom bernama
            **Z"** atau **Z_Score** yang berisi nilai Z"-Score dari perhitungan manual.
            """)

        # Selalu tampilkan distribusi Z-Score program
        st.markdown("---")
        st.markdown("### 📊 Distribusi Z\"-Score Program")
        z_valid_prog = df[df["Z_Score"].notna()]
        fig_z = go.Figure()
        for zona, color in [("Sehat","#27ae60"),("Grey Zone","#f39c12"),("Distress","#e74c3c")]:
            subset = z_valid_prog[z_valid_prog["Klasifikasi_Altman"] == zona] if "Klasifikasi_Altman" in df.columns else z_valid_prog
            fig_z.add_trace(go.Histogram(x=subset["Z_Score"], nbinsx=25,
                                         name=zona, marker_color=color, opacity=0.7))
        fig_z.add_vline(x=ALTMAN_SAFE,     line_dash="dash", line_color="green",
                        annotation_text=f"Cutoff Sehat ({ALTMAN_SAFE})")
        fig_z.add_vline(x=ALTMAN_DISTRESS, line_dash="dash", line_color="red",
                        annotation_text=f"Cutoff Distress ({ALTMAN_DISTRESS})")
        fig_z.update_layout(barmode="overlay",
                            title="Distribusi Z\"-Score (dihitung program)",
                            xaxis_title="Z\"-Score", yaxis_title="Frekuensi", height=360)
        st.plotly_chart(fig_z, use_container_width=True)

    # ── TAB 3: TABEL DETAIL ────────────────────────────────────────────────────
    with tab_cc3:
        st.markdown("### 📋 Tabel Detail Crosscheck")

        display_cols = [c for c in [
            "Ticker", "Tahun",
            "X1_WC_TA", "X2_RE_TA", "X3_EBIT_TA", "X4_BVE_TL",
            "Z_Score", "Klasifikasi_Altman",
            "K1_NI_2y", "K2_CFO_neg", "K3_TIE_lt1", "K4_EQ_neg",
            "Kriteria_Distress", "Ground_Truth", "Kondisi_Aktual",
        ] if c in df.columns]

        if has_zscore_file:
            display_cols.insert(display_cols.index("Z_Score") + 1, "Z_Score_File")
            df_display = df[display_cols].copy()
            df_display["Selisih_Z"] = (df_display["Z_Score"] -
                                       pd.to_numeric(df_display["Z_Score_File"], errors="coerce")).round(4)
        else:
            df_display = df[display_cols].copy()

        # Filter
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            f_yr_cc = st.multiselect("Filter Tahun:", sorted(df["Tahun"].unique()) if "Tahun" in df.columns else [], key="cc_yr")
        with col_f2:
            f_cap_cc = st.selectbox("Filter Capping X4:", ["Semua", "Hanya yang di-cap", "Tidak di-cap"], key="cc_cap")

        df_disp_f = df_display.copy()
        if f_yr_cc:
            df_disp_f = df_disp_f[df_disp_f["Tahun"].isin(f_yr_cc)]
        if f_cap_cc == "Hanya yang di-cap":
            df_disp_f = df_disp_f[mask_capped.reindex(df_disp_f.index, fill_value=False)]
        elif f_cap_cc == "Tidak di-cap":
            df_disp_f = df_disp_f[~mask_capped.reindex(df_disp_f.index, fill_value=False)]

        st.dataframe(df_disp_f.round(4), use_container_width=True, height=450)
        st.caption(f"Menampilkan {len(df_disp_f)} dari {len(df)} baris")

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button("⬇️ Download Crosscheck (Excel)",
                               data=to_excel_bytes(df_disp_f.round(4)),
                               file_name=f"crosscheck_zscore_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        with col_dl2:
            st.download_button("⬇️ Download Crosscheck (CSV)",
                               data=to_csv_bytes(df_disp_f.round(4)),
                               file_name=f"crosscheck_zscore_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                               mime="text/csv")


# ═══════════════════════════════════════════════════════════════════════════
# HALAMAN 5 → 6: MDA — MODEL KOEFISIEN BARU
# ═══════════════════════════════════════════════════════════════════════════
# Halaman ini mencari koefisien baru untuk Z_MDA dan menampilkan hasilnya.

elif page == t("page_mda"):
    st.markdown("## 🔬 MDA — Model Koefisien Baru")

    st.markdown("""
    <div class="info-box">
    <b>Halaman ini mencari koefisien baru (a, b, c, d) yang menggantikan koefisien Altman original
    (6.56, 3.26, 6.72, 1.05)</b> menggunakan <i>Multiple Discriminant Analysis</i> (MDA).<br><br>
    MDA adalah teknik statistik yang menemukan <b>fungsi linear terbaik</b> untuk memisahkan
    dua atau lebih kelompok — dalam hal ini: perusahaan <i>Distress</i> vs <i>Non-Distress</i>.
    Hasilnya adalah model yang disesuaikan dengan karakteristik data perusahaan properti Indonesia.
    </div>
    """, unsafe_allow_html=True)

    df = st.session_state["df_final"]
    if df is None:
        st.warning(t("warn_no_data"))
        st.stop()

    if "Z_Score" not in df.columns or "Ground_Truth" not in df.columns:
        st.warning("⚠️ Z\"-Score dan Ground Truth belum tersedia. Jalankan halaman **Perhitungan Z\"-Score** terlebih dahulu.")
        st.stop()

    # ── Pilih kolom fitur ──────────────────────────────────────────────────────
    feat_cols = []
    for col in ["X1_WC_TA","X2_RE_TA","X3_EBIT_TA","X4_BVE_TL"]:
        if col in df.columns: feat_cols.append(col)

    feat_labels = {
        "X1_WC_TA": "X₁ (WC/TA)",
        "X2_RE_TA":  "X₂ (RE/TA)",
        "X3_EBIT_TA": "X₃ (EBIT/TA)",
        "X4_BVE_TL": "X₄ (CE/TL)",
    }

    if len(feat_cols) < 4:
        st.error("❌ Komponen X1–X4 tidak ditemukan. Jalankan halaman Perhitungan Z\"-Score terlebih dahulu.")
        st.stop()

    # ── Info distribusi data ───────────────────────────────────────────────────
    df_valid = df.dropna(subset=feat_cols + ["Ground_Truth"])
    n_total_v  = len(df_valid)
    n_distress = int(df_valid["Ground_Truth"].sum())
    n_safe     = int((df_valid["Ground_Truth"] == 0).sum())

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Data Valid", n_total_v)
    col2.metric("🔴 Distress (GT)", n_distress, f"{n_distress/n_total_v*100:.1f}%")
    col3.metric("🟢 Non-Distress (GT)", n_safe, f"{n_safe/n_total_v*100:.1f}%")

    if n_distress < 5 or n_safe < 5:
        st.warning("⚠️ Data sangat tidak seimbang. MDA mungkin menghasilkan koefisien yang tidak stabil.")

    # ── Split training/testing ─────────────────────────────────────────────────
    st.markdown("### ⚙️ Pengaturan Split Training/Testing")
    st.markdown(f"""
    <div class="info-box">
    Training set digunakan untuk <b>melatih MDA</b> (mencari koefisien).
    Testing set digunakan untuk <b>mengevaluasi</b> performa model pada data yang belum pernah dilihat.<br>
    Proporsi saat ini: <b>Training {train_pct}%</b> | <b>Testing {test_pct}%</b>
    (dapat diubah di sidebar).
    </div>
    """, unsafe_allow_html=True)

    if st.button(t("btn_run_mda"), type="primary"):
        with st.spinner("⏳ Menjalankan MDA..."):
            try:
                # Split data secara stratified
                sss = StratifiedShuffleSplit(n_splits=1, test_size=test_pct/100, random_state=random_seed)
                X_all = df_valid[feat_cols].values
                y_all = df_valid["Ground_Truth"].astype(int).values

                try:
                    train_idx, test_idx = next(sss.split(X_all, y_all))
                except ValueError:
                    # Jika stratified gagal, pakai random
                    np.random.seed(random_seed)
                    idx = np.random.permutation(len(df_valid))
                    split_pt = int(len(df_valid) * train_pct / 100)
                    train_idx, test_idx = idx[:split_pt], idx[split_pt:]

                df_train_mda = df_valid.iloc[train_idx].copy()
                df_test_mda  = df_valid.iloc[test_idx].copy()

                # Simpan split
                st.session_state["df_train"] = df_train_mda.copy()
                st.session_state["df_test"]  = df_test_mda.copy()
                st.session_state["train_pct_used"] = train_pct
                st.session_state["test_pct_used"]  = test_pct

                # Jalankan MDA pada training set
                mda_result = run_mda(df_train_mda, feat_cols)
                st.session_state["mda_result"] = mda_result

                # Terapkan MDA ke seluruh dataset
                lda        = mda_result["lda"]
                c_low      = mda_result["c_low"]
                c_high     = mda_result["c_high"]
                dist_is_low= mda_result["dist_is_low"]

                df_with_mda = df.copy()
                valid_mask  = df_with_mda[feat_cols].notna().all(axis=1)
                X_full      = df_with_mda.loc[valid_mask, feat_cols].values
                z_mda_full  = X_full @ lda.coef_[0] + lda.intercept_[0]
                df_with_mda.loc[valid_mask, "Z_MDA"] = z_mda_full

                df_with_mda["Klasifikasi_MDA"] = df_with_mda["Z_MDA"].apply(
                    lambda z: classify_mda_zona(z, c_low, c_high, dist_is_low))

                st.session_state["df_final"] = df_with_mda.copy()

            except Exception as e:
                st.error(f"❌ MDA gagal: {e}")
                with st.expander("Detail Error"):
                    st.code(traceback.format_exc())
                st.stop()

    # ── Tampilkan Hasil MDA ────────────────────────────────────────────────────
    mda_res = st.session_state.get("mda_result")

    if mda_res is None:
        st.info("ℹ️ Tekan tombol **Jalankan MDA** di atas untuk memulai.")
    else:
        st.markdown("---")
        st.success("✅ MDA berhasil dijalankan! Lihat hasil di bawah.")

        coef       = mda_res["coef"]
        intercept  = mda_res["intercept"]
        c_opt      = mda_res["c_opt"]
        c_low      = mda_res["c_low"]
        c_high     = mda_res["c_high"]
        c_dist     = mda_res["centroid_dist"]
        c_safe     = mda_res["centroid_safe"]
        dist_is_low= mda_res["dist_is_low"]
        n_tr_mda   = mda_res["n_train"]
        n_dist_tr  = mda_res["n_distress"]
        n_safe_tr  = mda_res["n_safe"]

        tabs_mda = st.tabs([
            "📐 Langkah MDA",
            "📊 Koefisien & Formula",
            "🚦 Cutoff 3-Zona",
            "📈 Distribusi Z_MDA",
            "📋 Tabel Hasil",
            "⚖️ Perbandingan Koefisien",
        ])

        # ── TAB 1: LANGKAH MDA ────────────────────────────────────────────────
        with tabs_mda[0]:
            st.markdown("### 🔢 Proses MDA Step-by-Step")
            st.markdown("""
            <div class="info-box">
            <b>Apa itu MDA (Multiple Discriminant Analysis)?</b><br>
            MDA adalah teknik statistik yang ditemukan oleh R.A. Fisher (1936) dan digunakan
            Altman (1968) untuk membangun model Z-Score originalnya. Tujuannya: mencari
            <b>fungsi linear terbaik</b> yang memisahkan dua kelompok (Distress vs Non-Distress)
            sejauh mungkin. Di sini kita mereplikasi proses yang sama persis menggunakan
            data perusahaan properti Indonesia.
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="step-header">Langkah 1: Persiapan Data Training</div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="info-box">
            Dari total data valid, diambil <b>{train_pct}%</b> sebagai data training
            (<b>{n_tr_mda} baris</b>) menggunakan <i>Stratified Shuffle Split</i> —
            artinya proporsi Distress vs Non-Distress di training dijaga sama dengan
            proporsi di data original (tidak boleh kebetulan semua Distress masuk training).<br><br>
            <ul>
            <li>🔴 Distress: <b>{n_dist_tr} perusahaan-tahun</b>
                ({n_dist_tr/n_tr_mda*100:.1f}%)</li>
            <li>🟢 Non-Distress: <b>{n_safe_tr} perusahaan-tahun</b>
                ({n_safe_tr/n_tr_mda*100:.1f}%)</li>
            </ul>
            Data training ini yang dipakai MDA untuk "belajar" membedakan dua kelompok.
            Sisa {100-train_pct}% disimpan sebagai <b>testing set</b> — tidak pernah dilihat
            model selama training — untuk evaluasi yang adil.
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="step-header">Langkah 2: Menjalankan Linear Discriminant Analysis (LDA)</div>
            """, unsafe_allow_html=True)
            st.markdown("""
            <div class="info-box">
            MDA mencari <b>fungsi diskriminan linear</b> — kombinasi terbaik X₁, X₂, X₃, X₄
            yang paling mampu memisahkan Distress dari Non-Distress.<br><br>
            <b>Kriteria Fisher (Fisher's Criterion):</b><br>
            Fungsi yang dicari memaksimalkan rasio:<br>
            <code>J = (jarak antar centroid)² / (variasi dalam kelompok)</code><br>
            Artinya: model harus membuat kedua kelompok "sejauh mungkin" sekaligus
            "sekompak mungkin" di dalam kelompoknya masing-masing.<br><br>
            <b>Asumsi LDA yang perlu diketahui:</b><br>
            • Distribusi variabel mendekati normal per kelompok<br>
            • Matriks kovarians antar kelompok diasumsikan sama (homoskedastisitas)<br>
            • Dalam praktik replikasi Altman, asumsi ini sering tidak dipenuhi ketat
              namun model tetap robust — konsisten dengan literatur.<br><br>
            <b>Algoritma: Singular Value Decomposition (SVD)</b><br>
            SVD adalah metode numerik yang stabil untuk menghitung fungsi diskriminan,
            terutama ketika jumlah sampel relatif kecil dibanding jumlah variabel.
            Altman menggunakan prinsip yang sama dalam penelitian originalnya (1968).
            </div>
            """, unsafe_allow_html=True)

            was_flipped_disp = mda_res.get("was_flipped", False)
            if was_flipped_disp:
                coef_raw_disp = mda_res.get("coef_raw", coef)
                intercept_raw_disp = mda_res.get("intercept_raw", intercept)
                st.markdown(f"""
                <div class="warning-box">
                ℹ️ <b>Normalisasi Arah Koefisien (Transparansi Metodologi)</b><br>
                Koefisien <i>original</i> dari LDA:
                Z_raw = {coef_raw_disp.iloc[0]:.4f}·X₁ + {coef_raw_disp.iloc[1]:.4f}·X₂
                + {coef_raw_disp.iloc[2]:.4f}·X₃ + {coef_raw_disp.iloc[3]:.4f}·X₄
                + ({intercept_raw_disp:.4f})<br>
                Karena semua koefisien bernilai negatif, skor tinggi = Distress (berlawanan
                dengan Altman). Untuk kemudahan interpretasi dan konsistensi dengan konvensi
                Altman, semua koefisien dan intercept dinormalisasi dengan mengalikan −1.<br>
                <b>Ini tidak mengubah klasifikasi atau metrik apapun</b> — hanya membalik
                sumbu angka agar "skor tinggi = Sehat" seperti Altman.
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div class="step-header">Langkah 3: Fungsi Diskriminan yang Ditemukan</div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="mda-box">
            <b>Formula MDA Baru (setelah normalisasi arah):</b><br>
            Z_MDA = {coef.iloc[0]:.4f}·X₁ + {coef.iloc[1]:.4f}·X₂ + {coef.iloc[2]:.4f}·X₃ + {coef.iloc[3]:.4f}·X₄ + ({intercept:.4f})<br><br>
            <small>Interpretasi koefisien: semakin besar koefisien suatu variabel,
            semakin kuat pengaruh variabel itu dalam membedakan Distress dari Non-Distress.
            Koefisien positif = nilai tinggi mendorong ke zona Sehat.</small>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="step-header">Langkah 4: Hitung Centroid Masing-Masing Kelompok</div>
            """, unsafe_allow_html=True)
            _sep = abs(c_safe - c_dist)
            st.markdown(f"""
            <div class="info-box">
            <b>Centroid</b> adalah nilai rata-rata Z_MDA untuk tiap kelompok di training set:<br><br>
            🔴 Centroid Distress: <b>{c_dist:.4f}</b> (skor rendah = kondisi buruk)<br>
            🟢 Centroid Non-Distress: <b>{c_safe:.4f}</b> (skor tinggi = kondisi baik)<br><br>
            <b>Jarak antar centroid: {_sep:.4f}</b><br>
            Semakin jauh jarak ini, semakin baik model dalam memisahkan kedua kelompok.
            Sebagai referensi: jika jarak > 1.0, model dianggap mampu membedakan
            dengan baik. Jarak yang besar di sini adalah tanda model berhasil.
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="step-header">Langkah 5: Tentukan Cutoff Biner (Titik Tengah Centroid)</div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="info-box">
            Cutoff biner ditetapkan di <b>titik tengah</b> antara dua centroid — titik yang
            paling adil karena jaraknya sama ke kedua kelompok:<br><br>
            <b>c_opt = ({c_dist:.4f} + {c_safe:.4f}) / 2 = {c_opt:.4f}</b><br><br>
            Aturan klasifikasi biner:<br>
            🟢 Z_MDA ≥ {c_opt:.4f} → <b>Non-Distress</b><br>
            🔴 Z_MDA &lt; {c_opt:.4f} → <b>Distress</b><br><br>
            <small>Metode ini sama persis dengan cara Altman menentukan cutoff originalnya (1968):
            titik tengah antara nilai rata-rata kelompok sehat dan distress.</small>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="step-header">Langkah 6: Perluas ke 3 Zona (Boundary-Midpoint)</div>
            """, unsafe_allow_html=True)
            # Setelah normalisasi: arah selalu Z_MDA tinggi = Sehat
            _n_tn = len(mda_res.get("z_tn", []))
            _n_tp = len(mda_res.get("z_tp", []))
            _n_bd = len(mda_res.get("z_bd", []))
            st.markdown(f"""
            <div class="info-box">
            Menggunakan metode <b>Boundary-Midpoint</b> untuk memperluas dari 2 zona menjadi 3 zona:<br><br>
            <b>Cara kerja:</b><br>
            1. Klasifikasikan semua data training pakai cutoff biner (c_opt = {c_opt:.4f}):<br>
               &nbsp;&nbsp;• <b>TN ({_n_tn} obs)</b>: Aktual Non-Distress, prediksi Non-Distress (benar)<br>
               &nbsp;&nbsp;• <b>TP ({_n_tp} obs)</b>: Aktual Distress, prediksi Distress (benar)<br>
               &nbsp;&nbsp;• <b>Batas / BD ({_n_bd} obs)</b>: Salah klasifikasi (FP + FN) — observasi yang "ragu-ragu"<br><br>
            2. <b>c_high</b> = titik tengah antara nilai terendah TN dan nilai tertinggi BD<br>
               &nbsp;&nbsp;= ({mda_res.get("z_tn").min():.4f} + {mda_res.get("z_bd").max():.4f}) / 2 = <b>{c_high:.4f}</b><br>
               &nbsp;&nbsp;→ batas bawah zona Sehat<br><br>
            3. <b>c_low</b>  = titik tengah antara nilai terendah BD dan nilai tertinggi TP<br>
               &nbsp;&nbsp;= ({mda_res.get("z_bd").min():.4f} + {mda_res.get("z_tp").max():.4f}) / 2 = <b>{c_low:.4f}</b><br>
               &nbsp;&nbsp;→ batas atas zona Distress<br><br>
            <b>Hasil klasifikasi 3 zona:</b><br>
            🟢 Z_MDA > {c_high:.4f} → <b>Sehat</b><br>
            🟡 {c_low:.4f} ≤ Z_MDA ≤ {c_high:.4f} → <b>Grey Zone</b> (area ketidakpastian)<br>
            🔴 Z_MDA &lt; {c_low:.4f} → <b>Distress</b><br><br>
            <small>Grey Zone adalah area di mana model tidak cukup yakin — mirip dengan zona abu-abu
            1.10–2.60 pada Altman original. Perusahaan di zona ini perlu pemantauan lebih lanjut.</small>
            </div>
            """, unsafe_allow_html=True)

        # ── TAB 2: KOEFISIEN & FORMULA ────────────────────────────────────────
        with tabs_mda[1]:
            st.markdown("### 📊 Koefisien MDA yang Ditemukan")

            altman_coef_vals = [6.56, 3.26, 6.72, 1.05]
            coef_df = pd.DataFrame({
                "Variabel": [feat_labels.get(f, f) for f in feat_cols],
                "Nama Rasio": ["WC / Total Assets", "RE / Total Assets",
                               "EBIT / Total Assets", "Equity / Total Liabilities"],
                "Arti Ekonomi": [
                    "Likuiditas jangka pendek",
                    "Profitabilitas kumulatif",
                    "Efisiensi operasional",
                    "Leverage keuangan",
                ],
                "Koefisien Altman": altman_coef_vals,
                "Koefisien MDA Baru": coef.values.round(4),
                "Arah Pengaruh (MDA)": [
                    "↑ Nilai tinggi → lebih Sehat" if v > 0 else "↓ Nilai tinggi → lebih Distress"
                    for v in coef.values
                ],
                "Lebih Penting?": [
                    "✅ Ya" if abs(coef.iloc[i]) > altman_coef_vals[i] else "↘️ Kurang"
                    for i in range(4)
                ],
            })
            st.dataframe(coef_df, use_container_width=True, hide_index=True)

            was_flipped_coef = mda_res.get("was_flipped", False)
            coef_raw_c = mda_res.get("coef_raw", coef)
            intercept_raw_c = mda_res.get("intercept_raw", intercept)

            st.markdown(f"""
            <div class="mda-box">
            <b>Model Altman Original (sebagai referensi):</b><br>
            Z" = 6.56·X₁ + 3.26·X₂ + 6.72·X₃ + 1.05·X₄<br>
            <small>Cutoff: Sehat > 2.60 | Grey Zone 1.10–2.60 | Distress ≤ 1.10</small><br><br>
            <b>Model MDA Baru (Indonesia, setelah normalisasi):</b><br>
            Z_MDA = {coef.iloc[0]:.4f}·X₁ + {coef.iloc[1]:.4f}·X₂ + {coef.iloc[2]:.4f}·X₃ + {coef.iloc[3]:.4f}·X₄ + ({intercept:.4f})<br>
            <small>Cutoff: Sehat > {c_high:.4f} | Grey Zone {c_low:.4f}–{c_high:.4f} | Distress &lt; {c_low:.4f}</small><br><br>
            {"<b>Koefisien original LDA (sebelum normalisasi):</b><br>Z_raw = " + f"{coef_raw_c.iloc[0]:.4f}·X₁ + {coef_raw_c.iloc[1]:.4f}·X₂ + {coef_raw_c.iloc[2]:.4f}·X₃ + {coef_raw_c.iloc[3]:.4f}·X₄ + ({intercept_raw_c:.4f})<br>" if was_flipped_coef else ""}
            <small>Intercept pada Altman = 0 (tidak dihitung secara eksplisit dalam formula original).</small>
            </div>
            """, unsafe_allow_html=True)

            # Bar chart perbandingan koefisien
            fig_coef = go.Figure()
            fig_coef.add_trace(go.Bar(
                name="Altman Original", x=[feat_labels.get(f, f) for f in feat_cols],
                y=[6.56, 3.26, 6.72, 1.05], marker_color="#2d6a9f", opacity=0.7
            ))
            fig_coef.add_trace(go.Bar(
                name="MDA Baru", x=[feat_labels.get(f, f) for f in feat_cols],
                y=coef.values, marker_color="#e74c3c", opacity=0.8
            ))
            fig_coef.update_layout(
                barmode="group", title="Perbandingan Koefisien: Altman vs MDA Baru",
                xaxis_title="Variabel", yaxis_title="Koefisien", height=380
            )
            st.plotly_chart(fig_coef, use_container_width=True)

            st.markdown("""
            <div class="info-box">
            <b>Cara membaca koefisien:</b><br>
            Koefisien yang lebih besar = variabel tersebut lebih berpengaruh dalam membedakan
            perusahaan sehat dari distress. Koefisien negatif berarti nilai rasio yang tinggi
            justru meningkatkan kemungkinan distress (atau sebaliknya, tergantung arah model).
            </div>
            """, unsafe_allow_html=True)

        # ── TAB 3: CUTOFF 3-ZONA ──────────────────────────────────────────────
        with tabs_mda[2]:
            st.markdown("### 🚦 Cutoff 3-Zona — MDA Baru")

            col_c1, col_c2, col_c3 = st.columns(3)
            col_c1.metric("Cutoff Atas (c_high)", f"{c_high:.4f}",
                          help="Z_MDA > c_high → Sehat")
            col_c2.metric("Cutoff Bawah (c_low)",  f"{c_low:.4f}",
                          help="Z_MDA < c_low → Distress")
            col_c3.metric("Cutoff Biner (c_opt)",  f"{c_opt:.4f}",
                          help=f"Titik tengah centroid Distress ({c_dist:.4f}) dan Non-Distress ({c_safe:.4f})")

            if dist_is_low:
                sehat_rule   = f"Z_MDA > {c_high:.4f}"
                distress_rule= f"Z_MDA &lt; {c_low:.4f}"
            else:
                sehat_rule   = f"Z_MDA &lt; {c_low:.4f}"
                distress_rule= f"Z_MDA > {c_high:.4f}"
            st.markdown(f"""
            <div class="mda-box">
            <b>Klasifikasi Model MDA Baru:</b><br>
            🟢 <b>Sehat</b>: {sehat_rule}<br>
            🟡 <b>Grey Zone</b>: <b>{c_low:.4f}</b> ≤ Z_MDA ≤ <b>{c_high:.4f}</b><br>
            🔴 <b>Distress</b>: {distress_rule}
            </div>
            """, unsafe_allow_html=True)

            # Tabel perbandingan cutoff
            if dist_is_low:
                mda_zona_rows = [f"Z_MDA > {c_high:.4f}", f"{c_low:.4f} ≤ Z_MDA ≤ {c_high:.4f}", f"Z_MDA < {c_low:.4f}"]
            else:
                mda_zona_rows = [f"Z_MDA < {c_low:.4f}", f"{c_low:.4f} ≤ Z_MDA ≤ {c_high:.4f}", f"Z_MDA > {c_high:.4f}"]
            cutoff_comp = pd.DataFrame({
                "Zona": ["🟢 Sehat", "🟡 Grey Zone", "🔴 Distress"],
                "Cutoff Altman Original": [f"Z\" > {ALTMAN_SAFE}", f"{ALTMAN_DISTRESS} < Z\" ≤ {ALTMAN_SAFE}", f"Z\" ≤ {ALTMAN_DISTRESS}"],
                "Cutoff MDA Baru": mda_zona_rows,
            })
            st.dataframe(cutoff_comp, use_container_width=True, hide_index=True)

            # Detail boundary-midpoint
            z_tn = mda_res["z_tn"]
            z_tp = mda_res["z_tp"]
            z_bd = mda_res["z_bd"]

            st.markdown("#### 🔢 Detail Kelompok Boundary-Midpoint (Training Set)")
            tab_ss, tab_dd, tab_bd = st.tabs(["🟢 Sehat–Sehat (TN)", "🔴 Distress–Distress (TP)", "🟡 Batas (FP+FN)"])

            with tab_ss:
                st.markdown(f"**{len(z_tn)} observasi** — Aktual: Non-Distress, Prediksi: Non-Distress")
                if not z_tn.empty:
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Min Z_MDA", f"{z_tn.min():.4f}")
                    col_b.metric("Max Z_MDA", f"{z_tn.max():.4f}")
                    col_c.metric("Mean Z_MDA", f"{z_tn.mean():.4f}")
            with tab_dd:
                st.markdown(f"**{len(z_tp)} observasi** — Aktual: Distress, Prediksi: Distress")
                if not z_tp.empty:
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Min Z_MDA", f"{z_tp.min():.4f}")
                    col_b.metric("Max Z_MDA", f"{z_tp.max():.4f}")
                    col_c.metric("Mean Z_MDA", f"{z_tp.mean():.4f}")
            with tab_bd:
                st.markdown(f"**{len(z_bd)} observasi** — Misclassified (FP + FN = zona abu-abu)")
                if not z_bd.empty:
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Min Z_MDA", f"{z_bd.min():.4f}")
                    col_b.metric("Max Z_MDA", f"{z_bd.max():.4f}")
                    col_c.metric("Mean Z_MDA", f"{z_bd.mean():.4f}")

        # ── TAB 4: DISTRIBUSI Z_MDA ────────────────────────────────────────────
        with tabs_mda[3]:
            df_now = st.session_state["df_final"]
            if "Z_MDA" in df_now.columns:
                st.markdown("### 📈 Distribusi Z_MDA")
                z_mda_valid = df_now[df_now["Z_MDA"].notna()]

                fig_mda = go.Figure()
                for zona, color in [("Sehat","#27ae60"),("Grey Zone","#f39c12"),("Distress","#e74c3c")]:
                    if "Klasifikasi_MDA" in z_mda_valid.columns:
                        subset = z_mda_valid[z_mda_valid["Klasifikasi_MDA"] == zona]
                    else:
                        subset = z_mda_valid
                    fig_mda.add_trace(go.Histogram(x=subset["Z_MDA"], nbinsx=30,
                                                   name=zona, marker_color=color, opacity=0.7))
                fig_mda.add_vline(x=c_high, line_dash="dash", line_color="green",
                                  annotation_text=f"c_high={c_high:.4f}")
                fig_mda.add_vline(x=c_low,  line_dash="dash", line_color="red",
                                  annotation_text=f"c_low={c_low:.4f}")
                fig_mda.add_vline(x=c_opt,  line_dash="dot",  line_color="orange",
                                  annotation_text=f"c_opt={c_opt:.4f}")
                fig_mda.update_layout(barmode="overlay", title="Distribusi Z_MDA",
                                      xaxis_title="Z_MDA", yaxis_title="Frekuensi", height=360)
                st.plotly_chart(fig_mda, use_container_width=True)

                # Centroid markers
                fig_cent = go.Figure()
                mda_df_tr = mda_res.get("df_train_with_z")
                if mda_df_tr is not None:
                    for label, color in [(0, "#27ae60"), (1, "#e74c3c")]:
                        subset = mda_df_tr[mda_df_tr["Ground_Truth"] == label]
                        fig_cent.add_trace(go.Box(
                            y=subset["Z_MDA"],
                            name="Non-Distress" if label == 0 else "Distress",
                            marker_color=color
                        ))
                    fig_cent.update_layout(title="Distribusi Z_MDA per Kelas (Training Set)",
                                           yaxis_title="Z_MDA", height=360)
                    st.plotly_chart(fig_cent, use_container_width=True)

        # ── TAB 5: TABEL HASIL ────────────────────────────────────────────────
        with tabs_mda[4]:
            df_now = st.session_state["df_final"]
            if "Z_MDA" in df_now.columns and "Klasifikasi_MDA" in df_now.columns:
                st.markdown("### 📋 Tabel Hasil Lengkap — Altman vs MDA Baru")

                n_sehat_m  = (df_now["Klasifikasi_MDA"] == "Sehat").sum()
                n_grey_m   = (df_now["Klasifikasi_MDA"] == "Grey Zone").sum()
                n_dist_m   = (df_now["Klasifikasi_MDA"] == "Distress").sum()
                n_total_m  = df_now["Klasifikasi_MDA"].isin(["Sehat","Grey Zone","Distress"]).sum()

                c1, c2, c3 = st.columns(3)
                c1.metric("🟢 Sehat (MDA)",    n_sehat_m, f"{n_sehat_m/n_total_m*100:.1f}%" if n_total_m else "")
                c2.metric("🟡 Grey (MDA)",     n_grey_m,  f"{n_grey_m/n_total_m*100:.1f}%" if n_total_m else "")
                c3.metric("🔴 Distress (MDA)", n_dist_m,  f"{n_dist_m/n_total_m*100:.1f}%" if n_total_m else "")

                disp_cols = [c for c in ["Ticker","Nama_Perusahaan","Tahun",
                                          "X1_WC_TA","X2_RE_TA","X3_EBIT_TA","X4_BVE_TL",
                                          "Z_Score","Klasifikasi_Altman",
                                          "Z_MDA","Klasifikasi_MDA","Kondisi_Aktual"] if c in df_now.columns]
                df_disp = df_now[disp_cols].round(4)

                col_f1, col_f2 = st.columns(2)
                with col_f1:
                    f_yr_m = st.multiselect("Filter Tahun:", sorted(df_now["Tahun"].unique()) if "Tahun" in df_now.columns else [], key="fy_mda")
                with col_f2:
                    f_mda  = st.multiselect("Filter Zona MDA:", ["Sehat","Grey Zone","Distress"], key="fm_mda")

                df_disp_f = df_disp.copy()
                if f_yr_m: df_disp_f = df_disp_f[df_disp_f["Tahun"].isin(f_yr_m)]
                if f_mda and "Klasifikasi_MDA" in df_disp_f.columns:
                    df_disp_f = df_disp_f[df_disp_f["Klasifikasi_MDA"].isin(f_mda)]

                style_cols = [c for c in ["Klasifikasi_Altman","Klasifikasi_MDA"] if c in df_disp_f.columns]
                st.dataframe(
                    df_disp_f.style.map(color_classification, subset=style_cols) if style_cols else df_disp_f,
                    use_container_width=True, height=400
                )
                st.caption(f"Menampilkan {len(df_disp_f)} dari {len(df_now)} baris")

        # ── TAB 6: PERBANDINGAN KOEFISIEN ─────────────────────────────────────
        with tabs_mda[5]:
            st.markdown("### ⚖️ Interpretasi Perbandingan Koefisien")
            st.markdown("""
            <div class="info-box">
            <b>Cara membaca tabel ini:</b><br>
            Koefisien menunjukkan seberapa besar kontribusi variabel terhadap diskriminasi
            Distress vs Non-Distress. Koefisien positif besar = variabel tersebut
            meningkatkan Z secara signifikan (mendorong ke zona Sehat jika nilainya tinggi,
            atau ke Distress jika koefisien negatif).
            </div>
            """, unsafe_allow_html=True)

            var_names = ["X₁ (WC/TA)", "X₂ (RE/TA)", "X₃ (EBIT/TA)", "X₄ (CE/TL)"]
            altman_coef = [6.56, 3.26, 6.72, 1.05]

            interp_df = pd.DataFrame({
                "Variabel": var_names,
                "Interpretasi Ekonomi": [
                    "Likuiditas jangka pendek — kemampuan memenuhi kewajiban segera",
                    "Profitabilitas kumulatif — seberapa banyak laba ditahan",
                    "Efisiensi operasional — kemampuan hasilkan laba dari aset",
                    "Leverage keuangan — seberapa besar ekuitas vs utang",
                ],
                "Altman (1968)": altman_coef,
                "MDA Baru": coef.values.round(4),
                "Lebih Penting di MDA?": [
                    "✅ Ya" if abs(coef.iloc[i]) > altman_coef[i] else "↘️ Kurang" if abs(coef.iloc[i]) < altman_coef[i] else "≈ Sama"
                    for i in range(4)
                ],
            })
            st.dataframe(interp_df, use_container_width=True, hide_index=True)

            was_flipped_disp = mda_res.get("was_flipped", False)
            if was_flipped_disp:
                st.markdown("""
                <div class="success-box">
                ✅ <b>Arah model MDA telah dinormalisasi agar konsisten dengan Altman</b>:
                Koefisien original dari LDA menghasilkan arah terbalik, namun telah dibalik tandanya
                secara otomatis sehingga Z_MDA rendah = Distress, Z_MDA tinggi = Sehat —
                sama seperti Altman. Klasifikasi dan semua metrik tidak berubah.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="success-box">
                ✅ <b>Arah model MDA konsisten dengan Altman</b>:
                Z_MDA rendah → Distress, Z_MDA tinggi → Sehat. Tidak diperlukan normalisasi.
                </div>
                """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# HALAMAN 6: EVALUASI & PERBANDINGAN MODEL
# ═══════════════════════════════════════════════════════════════════════════
# Halaman evaluasi untuk membandingkan Altman, MDA Baru, dan Random Forest.

elif page == t("page_eval"):
    st.markdown("## 📊 Evaluasi & Perbandingan Model")

    df = st.session_state["df_final"]
    mda_res    = st.session_state.get("mda_result")
    df_test    = st.session_state.get("df_test")
    df_train   = st.session_state.get("df_train")
    train_used = st.session_state.get("train_pct_used", train_pct)
    test_used  = st.session_state.get("test_pct_used",  test_pct)

    if df is None:
        st.warning(t("warn_no_data"))
        st.stop()
    if "Z_Score" not in df.columns or "Ground_Truth" not in df.columns:
        st.warning("⚠️ Harap jalankan Perhitungan Z\"-Score terlebih dahulu.")
        st.stop()
    if mda_res is None:
        st.warning(t("warn_no_mda"))
        st.stop()
    if df_test is None:
        st.warning("⚠️ Testing set belum tersedia. Jalankan halaman **MDA** terlebih dahulu.")
        st.stop()

    c_low_ev   = mda_res["c_low"]
    c_high_ev  = mda_res["c_high"]
    c_opt_ev   = mda_res["c_opt"]
    coef_ev    = mda_res["coef"]
    intercept_ev = mda_res["intercept"]
    feat_cols_ev = mda_res["feat_cols"]
    dist_is_low  = mda_res["dist_is_low"]
    lda_ev     = mda_res["lda"]

    st.markdown(f"""
    <div class="info-box">
    📊 <b>Evaluasi dilakukan pada Testing Set</b> ({test_used}% dari total data)<br>
    Training: <b>{train_used}%</b> ({len(df_train)} baris) &nbsp;|&nbsp;
    Testing: <b>{test_used}%</b> ({len(df_test)} baris)<br>
    Halaman ini membandingkan <b>tiga model</b>: Altman Original, MDA Baru, dan Random Forest.
    </div>
    """, unsafe_allow_html=True)

    # Siapkan testing data
    df_test_ev = df_test.dropna(subset=feat_cols_ev + ["Ground_Truth", "Z_Score"]).copy()
    y_true = df_test_ev["Ground_Truth"].values.astype(int)
    z_alt  = df_test_ev["Z_Score"].values

    # Hitung Z_MDA pada testing set
    X_test_ev = df_test_ev[feat_cols_ev].values
    z_mda_test = X_test_ev @ lda_ev.coef_[0] + lda_ev.intercept_[0]

    # Prediksi biner
    y_pred_altman = (z_alt <= ALTMAN_DISTRESS).astype(int)
    if dist_is_low:
        y_pred_mda = (z_mda_test < c_opt_ev).astype(int)
    else:
        y_pred_mda = (z_mda_test >= c_opt_ev).astype(int)

    def calc_metrics(y_true, y_pred, z_scores=None, higher_is_distress=False):
        if len(np.unique(y_true)) < 2:
            return {}
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,0)
        sens = tp/(tp+fn) if (tp+fn) > 0 else 0
        spec = tn/(tn+fp) if (tn+fp) > 0 else 0
        auc_val = None
        if z_scores is not None:
            try:
                # Jika higher_is_distress=True, skor tinggi = distress → pakai +z
                # Jika higher_is_distress=False, skor tinggi = sehat → balik ke -z
                scores_for_auc = np.array(z_scores) if higher_is_distress else -np.array(z_scores)
                auc_val = roc_auc_score(y_true, scores_for_auc)
            except Exception:
                pass
        return {
            "Akurasi":   accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall":    recall_score(y_true, y_pred, zero_division=0),
            "F1-Score":  f1_score(y_true, y_pred, zero_division=0),
            "Sensitivity": sens,
            "Specificity": spec,
            "Youden's J":  sens + spec - 1,
            "AUC":         auc_val,
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        }

    # Altman: Z tinggi = sehat → higher_is_distress=False (pakai -z untuk AUC)
    # MDA: setelah normalisasi, Z_MDA tinggi = sehat → higher_is_distress=False juga
    met_alt = calc_metrics(y_true, y_pred_altman, z_alt,      higher_is_distress=False)
    met_mda = calc_metrics(y_true, y_pred_mda,    z_mda_test, higher_is_distress=False)

    tabs_eval = st.tabs([
        "📈 Altman Original",
        "🔬 MDA Baru",
        "⚖️ Perbandingan Langsung",
        "📉 Kurva ROC",
        "🔲 Confusion Matrix 3-Zona",
    ])

    def show_cm_fig(y_true, y_pred, title):
        cm = confusion_matrix(y_true, y_pred)
        fig = px.imshow(cm, text_auto=True,
                        labels=dict(x="Prediksi", y="Aktual"),
                        x=["Non-Distress","Distress"], y=["Non-Distress","Distress"],
                        color_continuous_scale=["#eaf4fb","#2d6a9f"], title=title)
        fig.update_layout(height=340)
        return fig

    def show_metrics_df(met: dict) -> pd.DataFrame:
        rows = []
        for k, v in met.items():
            if k in ("TP","TN","FP","FN"):
                rows.append({"Metrik": k, "Nilai": str(v), "Keterangan": {
                    "TP": "Distress terdeteksi benar",
                    "TN": "Non-Distress terdeteksi benar",
                    "FP": "Non-Distress salah diprediksi Distress (Type I Error)",
                    "FN": "Distress tidak terdeteksi (Type II Error — paling berbahaya!)",
                }[k]})
            elif v is not None:
                rows.append({"Metrik": k, "Nilai": f"{v:.4f}", "Keterangan": {
                    "Akurasi":   "Proporsi prediksi benar dari total data",
                    "Precision": "Dari prediksi Distress, berapa yang benar-benar Distress",
                    "Recall":    "Dari aktual Distress, berapa yang berhasil terdeteksi",
                    "F1-Score":  "Harmonic mean Precision dan Recall",
                    "Sensitivity": "True Positive Rate — kemampuan deteksi Distress",
                    "Specificity": "True Negative Rate — kemampuan deteksi Non-Distress",
                    "Youden's J":  "Sensitivity + Specificity − 1 (0=random, 1=sempurna)",
                    "AUC":         "Kemampuan diskriminasi model (0.5=random, 1=sempurna)",
                }.get(k, "")})
        return pd.DataFrame(rows)

    # ── TAB ALTMAN ─────────────────────────────────────────────────────────────
    with tabs_eval[0]:
        st.markdown(f"### 📈 Evaluasi Model Altman Original (Cutoff = {ALTMAN_DISTRESS})")
        if met_alt:
            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("Akurasi",     f"{met_alt.get('Akurasi', 0):.4f}")
            c2.metric("Sensitivity", f"{met_alt.get('Sensitivity', 0):.4f}")
            c3.metric("Specificity", f"{met_alt.get('Specificity', 0):.4f}")
            c4.metric("Youden's J",  f"{met_alt.get('Youden\'s J', 0):.4f}")
            c5.metric("AUC",         f"{met_alt.get('AUC', 0):.4f}" if met_alt.get('AUC') else "-")

            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(show_cm_fig(y_true, y_pred_altman, "Confusion Matrix — Altman Original"),
                                use_container_width=True)
            with col2:
                st.dataframe(show_metrics_df(met_alt), use_container_width=True, hide_index=True)

        st.markdown("""
        <div class="info-box">
        <b>Cutoff Altman:</b> Z" ≤ 1.10 → Distress | Z" > 2.60 → Sehat<br>
        Model ini menggunakan koefisien original Altman (1968) dan cutoff yang sama,
        dievaluasi pada data perusahaan properti Indonesia.
        </div>
        """, unsafe_allow_html=True)

    # ── TAB MDA BARU ───────────────────────────────────────────────────────────
    with tabs_eval[1]:
        st.markdown(f"### 🔬 Evaluasi Model MDA Baru (Cutoff biner = {c_opt_ev:.4f})")
        if met_mda:
            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("Akurasi",     f"{met_mda.get('Akurasi', 0):.4f}")
            c2.metric("Sensitivity", f"{met_mda.get('Sensitivity', 0):.4f}")
            c3.metric("Specificity", f"{met_mda.get('Specificity', 0):.4f}")
            c4.metric("Youden's J",  f"{met_mda.get('Youden\'s J', 0):.4f}")
            c5.metric("AUC",         f"{met_mda.get('AUC', 0):.4f}" if met_mda.get('AUC') else "-")

            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(show_cm_fig(y_true, y_pred_mda, "Confusion Matrix — MDA Baru"),
                                use_container_width=True)
            with col2:
                st.dataframe(show_metrics_df(met_mda), use_container_width=True, hide_index=True)

        st.markdown(f"""
        <div class="mda-box">
        <b>Formula MDA Baru:</b><br>
        Z_MDA = {coef_ev.iloc[0]:.4f}·X₁ + {coef_ev.iloc[1]:.4f}·X₂ + {coef_ev.iloc[2]:.4f}·X₃ + {coef_ev.iloc[3]:.4f}·X₄ + ({intercept_ev:.4f})<br>
        Cutoff biner: {c_opt_ev:.4f} | c_low: {c_low_ev:.4f} | c_high: {c_high_ev:.4f}
        </div>
        """, unsafe_allow_html=True)

    # ── TAB PERBANDINGAN ───────────────────────────────────────────────────────
    with tabs_eval[2]:
        st.markdown("### ⚖️ Perbandingan Langsung: Altman vs MDA Baru vs Random Forest")

        rf_res_ev = st.session_state.get("rf_results")

        metrik_keys = ["Akurasi","Precision","Recall","F1-Score",
                       "Sensitivity","Specificity","Youden's J","AUC"]

        comp_data = {"Metrik": metrik_keys}
        comp_data["Altman Original"] = [
            f"{met_alt.get(k, 'N/A'):.4f}" if isinstance(met_alt.get(k), float) else str(met_alt.get(k,"—"))
            for k in metrik_keys
        ]
        comp_data["MDA Baru"] = [
            f"{met_mda.get(k, 'N/A'):.4f}" if isinstance(met_mda.get(k), float) else str(met_mda.get(k,"—"))
            for k in metrik_keys
        ]

        if rf_res_ev is not None:
            y_t_rf = rf_res_ev["y_test"]
            y_p_rf = rf_res_ev["y_pred"]
            y_proba_rf_ev = rf_res_ev.get("y_proba")
            le_rf  = rf_res_ev["le"]
            # Ubah ke biner (Distress=1 vs lainnya)
            y_t_rf_bin = (le_rf.inverse_transform(y_t_rf) == "Distress").astype(int)
            y_p_rf_bin = (le_rf.inverse_transform(y_p_rf) == "Distress").astype(int)
            # Ambil probabilitas kelas Distress untuk AUC
            proba_distress_rf = None
            if y_proba_rf_ev is not None:
                try:
                    dist_idx = list(le_rf.classes_).index("Distress")
                    proba_distress_rf = y_proba_rf_ev[:, dist_idx]
                except (ValueError, IndexError):
                    pass
            met_rf = calc_metrics(y_t_rf_bin, y_p_rf_bin,
                                  z_scores=proba_distress_rf, higher_is_distress=True)
            comp_data["Random Forest"] = [
                f"{met_rf.get(k, 'N/A'):.4f}" if isinstance(met_rf.get(k), float) else str(met_rf.get(k,"—"))
                for k in metrik_keys
            ]
        else:
            comp_data["Random Forest"] = ["— (belum dilatih)"] * len(metrik_keys)

        comp_df = pd.DataFrame(comp_data)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Bar chart perbandingan
        metrik_vis = ["Akurasi","Sensitivity","Specificity","Youden's J"]
        models = ["Altman Original", "MDA Baru"]
        if rf_res_ev: models.append("Random Forest")
        colors = ["#2d6a9f", "#e74c3c", "#27ae60"]

        fig_comp = go.Figure()
        for j, model in enumerate(models):
            vals = []
            for mk in metrik_vis:
                src = met_alt if model == "Altman Original" else (met_mda if model == "MDA Baru" else met_rf)
                v = src.get(mk)
                vals.append(v if v is not None else 0)
            fig_comp.add_trace(go.Bar(name=model, x=metrik_vis, y=vals,
                                      marker_color=colors[j], opacity=0.85))
        fig_comp.update_layout(barmode="group", title="Perbandingan Metrik: Altman vs MDA vs RF",
                               yaxis_title="Nilai Metrik", height=400, yaxis_range=[0,1])
        st.plotly_chart(fig_comp, use_container_width=True)

        # Simpan eval_results ke session — format numeric untuk export + format string untuk tampilan
        # Buat versi numerik (untuk export Excel dengan angka, bukan string)
        comp_data_num = {"Metrik": metrik_keys}
        comp_data_num["Altman Original"] = [met_alt.get(k) for k in metrik_keys]
        comp_data_num["MDA Baru"]    = [met_mda.get(k) for k in metrik_keys]
        if rf_res_ev is not None:
            comp_data_num["Random Forest"] = [met_rf.get(k) for k in metrik_keys]
        else:
            comp_data_num["Random Forest"] = [None] * len(metrik_keys)
        comp_df_num = pd.DataFrame(comp_data_num)
        st.session_state["eval_results"] = {
            "display": comp_df,       # untuk ditampilkan (string, 4 desimal)
            "numeric": comp_df_num,   # untuk export Excel (angka)
            "met_alt": met_alt,
            "met_mda": met_mda,
            "met_rf":  met_rf if rf_res_ev is not None else None,
        }
        # Interpretasi
        st.markdown("### 💡 Interpretasi Hasil")
        if met_alt and met_mda:
            delta_acc = met_mda["Akurasi"] - met_alt["Akurasi"]
            delta_j   = met_mda["Youden's J"] - met_alt["Youden's J"]
            if delta_acc > 0:
                st.success(f"✅ Model MDA Baru lebih akurat dari Altman: +{delta_acc:.4f} ({delta_acc*100:.2f}%)")
            elif delta_acc < 0:
                st.warning(f"⚠️ Model Altman lebih akurat dari MDA Baru: {delta_acc:.4f} ({delta_acc*100:.2f}%)")
            else:
                st.info("ℹ️ Akurasi kedua model setara.")

            if delta_j > 0:
                st.success(f"✅ Youden's J MDA Baru lebih baik: +{delta_j:.4f}")
            else:
                st.info(f"ℹ️ Youden's J Altman lebih baik atau setara: {delta_j:.4f}")

        st.markdown("""
        <div class="info-box">
        <b>Catatan Metodologi:</b><br>
        Semua metrik dihitung pada <b>testing set</b> yang tidak pernah dilihat selama training.
        Ini memastikan evaluasi yang adil dan tidak bias.<br><br>
        <b>Type II Error (FN)</b> = kasus Distress yang tidak terdeteksi — ini yang paling berbahaya
        karena perusahaan dianggap sehat padahal sebenarnya bermasalah.
        Perhatikan nilai <b>Recall/Sensitivity</b> untuk menilai kemampuan deteksi Distress.
        </div>
        """, unsafe_allow_html=True)

    # ── TAB ROC ────────────────────────────────────────────────────────────────
    with tabs_eval[3]:
        st.markdown("### 📉 Kurva ROC — Altman vs MDA Baru")

        if len(np.unique(y_true)) < 2:
            st.error("❌ Testing set hanya punya satu kelas — kurva ROC tidak dapat dibuat.")
        else:
            try:
                fpr_alt, tpr_alt, _ = roc_curve(y_true, -z_alt)
                # Altman: tinggi=sehat → negatif untuk ROC (supaya distress=positif)
                # MDA: setelah normalisasi, tinggi=sehat → negatif juga
                _mda_score_roc = -z_mda_test
                fpr_mda, tpr_mda, _ = roc_curve(y_true, _mda_score_roc)
                auc_alt = roc_auc_score(y_true, -z_alt)
                auc_mda = roc_auc_score(y_true, _mda_score_roc)
            except Exception as e:
                st.error(f"❌ Gagal membuat kurva ROC: {e}")
                st.stop()

            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=fpr_alt, y=tpr_alt, mode="lines",
                                         name=f"Altman Original (AUC={auc_alt:.4f})",
                                         line=dict(color="#2d6a9f", width=2.5)))
            fig_roc.add_trace(go.Scatter(x=fpr_mda, y=tpr_mda, mode="lines",
                                         name=f"MDA Baru (AUC={auc_mda:.4f})",
                                         line=dict(color="#e74c3c", width=2.5)))
            fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                                         name="Random Classifier",
                                         line=dict(color="gray", dash="dash", width=1)))
            fig_roc.update_layout(
                title="Kurva ROC: Altman vs MDA Baru (Testing Set)",
                xaxis_title="False Positive Rate (1 − Specificity)",
                yaxis_title="True Positive Rate (Sensitivity)",
                height=480, legend=dict(orientation="h", yanchor="bottom", y=-0.35)
            )
            st.plotly_chart(fig_roc, use_container_width=True)

            c1, c2, c3 = st.columns(3)
            c1.metric("AUC — Altman", f"{auc_alt:.4f}")
            c2.metric("AUC — MDA Baru", f"{auc_mda:.4f}")
            c3.metric("Selisih AUC", f"{auc_mda - auc_alt:+.4f}")

            st.markdown("""
            <div class="info-box">
            <b>Kurva ROC</b> menunjukkan trade-off antara Sensitivity (kemampuan deteksi Distress)
            dan 1-Specificity (tingkat kesalahan prediksi Non-Distress sebagai Distress).<br>
            Semakin kurva "menjorok ke kiri atas", semakin baik model.
            AUC = 0.5 berarti model tidak lebih baik dari tebakan acak.
            AUC = 1.0 berarti model sempurna.
            </div>
            """, unsafe_allow_html=True)

    # ── TAB CM 3-ZONA ─────────────────────────────────────────────────────────
    with tabs_eval[4]:
        st.markdown("### 🔲 Confusion Matrix 3-Zona")

        zona_order = ["Sehat", "Grey Zone", "Distress"]

        # Prediksi 3-zona pada testing set
        # Setelah normalisasi arah di run_mda, Z_MDA tinggi = Sehat selalu berlaku
        df_test_ev["Pred_Altman_3K"] = df_test_ev["Z_Score"].apply(classify_altman)
        df_test_ev["Pred_MDA_3K"]    = pd.Series(z_mda_test, index=df_test_ev.index).apply(
            lambda z: classify_mda_zona(z, c_low_ev, c_high_ev))

        # Ground Truth 3-zona berdasarkan kriteria
        if "Kriteria_Distress" in df_test_ev.columns:
            df_test_ev["GT_3K"] = df_test_ev["Kriteria_Distress"].apply(kriteria_to_zona)
        else:
            df_test_ev["GT_3K"] = np.nan

        tab_cm1, tab_cm2 = st.tabs(["Altman 3-Zona", "MDA Baru 3-Zona"])

        with tab_cm1:
            df_cm_alt = df_test_ev[
                df_test_ev["GT_3K"].isin(zona_order) &
                df_test_ev["Pred_Altman_3K"].isin(zona_order)
            ]
            if len(df_cm_alt) > 0:
                cm3_alt = pd.crosstab(df_cm_alt["GT_3K"], df_cm_alt["Pred_Altman_3K"],
                                      rownames=["Aktual"], colnames=["Prediksi Altman"]
                                      ).reindex(index=zona_order, columns=zona_order, fill_value=0)
                fig_cm3_alt = px.imshow(cm3_alt.values, text_auto=True,
                                        x=[f"Pred: {z}" for z in zona_order],
                                        y=[f"Aktual: {z}" for z in zona_order],
                                        color_continuous_scale=["#eaf4fb","#2d6a9f"],
                                        title=f"Confusion Matrix 3×3 — Altman ({len(df_cm_alt)} baris)")
                fig_cm3_alt.update_layout(height=400)
                st.plotly_chart(fig_cm3_alt, use_container_width=True)
                st.dataframe(cm3_alt, use_container_width=True)
                n_correct = sum(int(cm3_alt.loc[z,z]) for z in zona_order if z in cm3_alt.index and z in cm3_alt.columns)
                st.metric("Akurasi 3-Zona Altman", f"{n_correct/len(df_cm_alt):.4f}" if len(df_cm_alt) > 0 else "—")

        with tab_cm2:
            df_cm_mda = df_test_ev[
                df_test_ev["GT_3K"].isin(zona_order) &
                df_test_ev["Pred_MDA_3K"].isin(zona_order)
            ]
            if len(df_cm_mda) > 0:
                cm3_mda = pd.crosstab(df_cm_mda["GT_3K"], df_cm_mda["Pred_MDA_3K"],
                                      rownames=["Aktual"], colnames=["Prediksi MDA"]
                                      ).reindex(index=zona_order, columns=zona_order, fill_value=0)
                fig_cm3_mda = px.imshow(cm3_mda.values, text_auto=True,
                                        x=[f"Pred: {z}" for z in zona_order],
                                        y=[f"Aktual: {z}" for z in zona_order],
                                        color_continuous_scale=["#fff0f0","#e74c3c"],
                                        title=f"Confusion Matrix 3×3 — MDA Baru ({len(df_cm_mda)} baris)")
                fig_cm3_mda.update_layout(height=400)
                st.plotly_chart(fig_cm3_mda, use_container_width=True)
                st.dataframe(cm3_mda, use_container_width=True)
                n_correct = sum(int(cm3_mda.loc[z,z]) for z in zona_order if z in cm3_mda.index and z in cm3_mda.columns)
                st.metric("Akurasi 3-Zona MDA Baru", f"{n_correct/len(df_cm_mda):.4f}" if len(df_cm_mda) > 0 else "—")


# ═══════════════════════════════════════════════════════════════════════════
# HALAMAN 7: RANDOM FOREST
# ═══════════════════════════════════════════════════════════════════════════
# Halaman pembanding machine learning untuk mengecek apakah RF lebih baik.

elif page == t("page_rf"):
    st.markdown("## 🌲 Random Forest — Model Pembanding")

    st.markdown("""
    <div class="info-box">
    <b>Random Forest</b> adalah algoritma machine learning yang membangun banyak pohon keputusan
    secara bersamaan dan menggabungkan hasilnya. Di halaman ini, Random Forest dilatih sebagai
    <b>pembanding independen</b> terhadap Altman dan MDA Baru.<br><br>
    Target label: <b>3-zona independen</b> berdasarkan jumlah kriteria distress terpenuhi —
    bukan dari Z"-Score agar perbandingan bersifat objektif.
    </div>
    """, unsafe_allow_html=True)

    df = st.session_state["df_final"]
    if df is None:
        st.warning(t("warn_no_data"))
        st.stop()

    feat_cols = []
    feat_labels_rf = []
    for col in ["X1_WC_TA","X2_RE_TA","X3_EBIT_TA","X4_BVE_TL"]:
        if col in df.columns: feat_cols.append(col)
    feat_labels_rf = ["X₁ (WC/TA)", "X₂ (RE/TA)", "X₃ (EBIT/TA)", "X₄ (CE/TL)"]

    for supp in [("NI_TA","NI/TA"),("CFO_TA","CFO/TA"),("TL_TA","TL/TA")]:
        if supp[0] in df.columns:
            feat_cols.append(supp[0]); feat_labels_rf.append(supp[1])

    if len(feat_cols) < 4:
        st.warning("⚠️ Komponen X1–X4 tidak ditemukan. Jalankan halaman Perhitungan Z\"-Score terlebih dahulu.")
        st.stop()
    if "Kriteria_Distress" not in df.columns:
        st.warning("⚠️ Ground Truth belum tersedia. Jalankan halaman Perhitungan Z\"-Score terlebih dahulu.")
        st.stop()

    df["RF_Label_3K"] = df["Kriteria_Distress"].apply(kriteria_to_zona)
    zona_order = ["Sehat", "Grey Zone", "Distress"]

    df_rf = df[[c for c in feat_cols + ["RF_Label_3K","Ground_Truth","Z_Score","Kriteria_Distress"] if c in df.columns]].copy()
    df_rf = df_rf.dropna(subset=feat_cols + ["RF_Label_3K"])
    for mc in ["Ticker","Tahun","Nama_Perusahaan","Z_MDA","Klasifikasi_MDA"]:
        if mc in df.columns:
            df_rf[mc] = df.loc[df_rf.index, mc]

    n_valid    = len(df_rf)
    n_safe_rf  = (df_rf["RF_Label_3K"]=="Sehat").sum()
    n_grey_rf  = (df_rf["RF_Label_3K"]=="Grey Zone").sum()
    n_dist_rf  = (df_rf["RF_Label_3K"]=="Distress").sum()

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Valid",    n_valid)
    c2.metric("🟢 Sehat",      n_safe_rf, f"{n_safe_rf/n_valid*100:.1f}%")
    c3.metric("🟡 Grey Zone",  n_grey_rf, f"{n_grey_rf/n_valid*100:.1f}%")
    c4.metric("🔴 Distress",   n_dist_rf, f"{n_dist_rf/n_valid*100:.1f}%")

    st.markdown("### ⚙️ Parameter Random Forest")
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        n_estimators  = st.slider(t("rf_n_trees"), 50, 500, 200, 50)
        max_depth     = st.select_slider(t("rf_max_depth"), options=[None,2,3,4,5,6,8,10], value=None)
    with col_p2:
        min_samples_split = st.slider(t("rf_min_split"), 2, 20, 2)
        min_samples_leaf  = st.slider(t("rf_min_leaf"),  1, 10, 2)
    with col_p3:
        max_features_opt = st.selectbox(t("rf_max_feat"), ["sqrt","log2",None])
        class_weight_opt = st.selectbox(t("rf_class_wt"), ["balanced", None])

    mask_valid_label = df_rf["RF_Label_3K"].isin(zona_order)
    df_rf = df_rf[mask_valid_label].copy()
    le = LabelEncoder()
    le.fit(zona_order)
    y_encoded = le.transform(df_rf["RF_Label_3K"].values)
    X_all     = df_rf[feat_cols].values

    if st.button(t("btn_train_rf"), type="primary"):
        if n_safe_rf < 2 or n_grey_rf < 2 or n_dist_rf < 2:
            st.error(f"❌ Data tidak cukup untuk split stratified. Diperlukan minimal 2 sampel per kelas. "
                     f"(Sehat: {n_safe_rf}, Grey Zone: {n_grey_rf}, Distress: {n_dist_rf})")
            st.stop()
        # Split Training Random Forest
        with st.spinner("⏳ Training Random Forest..."):
            sss_rf = StratifiedShuffleSplit(n_splits=1, test_size=test_pct/100, random_state=random_seed)
            try:
                train_idx, test_idx = next(sss_rf.split(X_all, y_encoded))
            except ValueError as e:
                st.error(f"❌ Split gagal: {e}")
                st.stop()

            X_train, X_test = X_all[train_idx], X_all[test_idx]
            y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
            df_test_rf      = df_rf.iloc[test_idx].copy()
            # Model Random Forest dibentuk
            rf_model = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=max_depth,
                min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                max_features=max_features_opt, class_weight=class_weight_opt,
                random_state=random_seed, n_jobs=-1,
            )
            # Model Random Forest dilatih
            rf_model.fit(X_train, y_train)
            y_pred_rf  = rf_model.predict(X_test)
            y_proba_rf = rf_model.predict_proba(X_test)
            cv_scores  = cross_val_score(rf_model, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)

            # ── Prediksi SELURUH data (bukan hanya testing set) ───────────────
            y_pred_all   = rf_model.predict(X_all)
            y_proba_all  = rf_model.predict_proba(X_all)
            pred_labels  = le.inverse_transform(y_pred_all)
            dist_idx_all = list(le.classes_).index("Distress") if "Distress" in le.classes_ else 0

            # Tulis kolom Prediksi_RF dan Proba_RF_Distress ke df_final
            df_updated = st.session_state["df_final"].copy()
            # df_rf sudah di-filter valid (dropna + mask label), gunakan indexnya
            df_updated.loc[df_rf.index, "Prediksi_RF"]        = pred_labels
            df_updated.loc[df_rf.index, "Proba_RF_Distress"]  = y_proba_all[:, dist_idx_all].round(4)
            # Tandai split (train/test) untuk informasi
            split_labels = pd.Series("Training", index=df_rf.index)
            split_labels.iloc[test_idx] = "Testing"
            df_updated.loc[df_rf.index, "RF_Split"] = split_labels.values
            st.session_state["df_final"] = df_updated

            st.session_state["rf_model"]              = rf_model
            st.session_state["rf_feature_importance"] = rf_model.feature_importances_
            st.session_state["rf_results"] = {
                "y_train": y_train, "y_test": y_test,
                "y_pred":  y_pred_rf, "y_proba": y_proba_rf,
                "df_test": df_test_rf, "label_names": zona_order, "le": le,
                "feat_cols": feat_cols, "feat_labels": feat_labels_rf,
                "cv_scores": cv_scores, "n_estimators": n_estimators,
                "max_depth": max_depth, "n_train": len(X_train), "n_test": len(X_test),
            }

        st.success(f"✅ Random Forest dilatih! ({n_estimators} pohon | {len(X_train)} training | {len(X_test)} testing) — Prediksi untuk seluruh {len(df_rf)} data tersimpan ke df_final.")

    rf_res = st.session_state.get("rf_results")
    if rf_res is None:
        st.info("ℹ️ Tekan tombol **Latih Random Forest** untuk memulai.")
    else:
        st.markdown("---")
        y_test_r  = rf_res["y_test"]
        y_pred_r  = rf_res["y_pred"]
        cv_scores = rf_res["cv_scores"]
        df_test_r = rf_res["df_test"]

        tabs_rf = st.tabs([t("rf_perf_title"), t("rf_feat_title"), t("rf_cm_title"), t("rf_pred_title")])

        with tabs_rf[0]:
            acc_rf     = accuracy_score(y_test_r, y_pred_r)
            macro_f1   = f1_score(y_test_r, y_pred_r, average="macro",    zero_division=0)
            weight_f1  = f1_score(y_test_r, y_pred_r, average="weighted", zero_division=0)

            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric(t("metric_accuracy"),  f"{acc_rf:.4f}")
            c2.metric(t("metric_macro_f1"),  f"{macro_f1:.4f}")
            c3.metric("Weighted F1",          f"{weight_f1:.4f}")
            c4.metric(t("metric_cv_mean"),   f"{cv_scores.mean():.4f}")
            c5.metric(t("metric_cv_std"),    f"{cv_scores.std():.4f}")

            st.markdown("#### Classification Report")
            report = classification_report(y_test_r, y_pred_r,
                                            target_names=zona_order, zero_division=0, output_dict=True)
            report_df = pd.DataFrame(report).T.round(4)
            st.dataframe(report_df, use_container_width=True)

        with tabs_rf[1]:
            importances = st.session_state["rf_feature_importance"]
            imp_df = pd.DataFrame({"Fitur": rf_res["feat_labels"], "Importance": importances})
            imp_df = imp_df.sort_values("Importance", ascending=True)
            fig_fi = px.bar(imp_df, x="Importance", y="Fitur", orientation="h",
                            title="Feature Importance — Random Forest",
                            color="Importance", color_continuous_scale="blues")
            fig_fi.update_layout(height=360)
            st.plotly_chart(fig_fi, use_container_width=True)

        with tabs_rf[2]:
            cm_rf = confusion_matrix(y_test_r, y_pred_r)
            fig_cm_rf = px.imshow(cm_rf, text_auto=True,
                                  labels=dict(x="Prediksi", y="Aktual"),
                                  x=[f"Pred: {z}" for z in zona_order],
                                  y=[f"Aktual: {z}" for z in zona_order],
                                  color_continuous_scale=["#eafaf1","#27ae60"],
                                  title="Confusion Matrix 3×3 — Random Forest")
            fig_cm_rf.update_layout(height=420)
            st.plotly_chart(fig_cm_rf, use_container_width=True)

        with tabs_rf[3]:
            st.markdown("### 🔮 Prediksi per Observasi (Testing Set)")
            pred_df = df_test_r.copy()
            pred_df["Prediksi_RF"]  = le.inverse_transform(y_pred_r)
            pred_df["Label_Aktual"] = le.inverse_transform(y_test_r)
            pred_df["Benar?"]       = (pred_df["Prediksi_RF"] == pred_df["Label_Aktual"]).map({True:"✅", False:"❌"})

            disp_cols_rf = [c for c in ["Ticker","Tahun","Z_Score","Z_MDA","Label_Aktual",
                                         "Prediksi_RF","Benar?"] if c in pred_df.columns]
            st.dataframe(pred_df[disp_cols_rf].round(4), use_container_width=True, height=400)

            st.download_button(
                t("btn_dl_rf_pred"),
                data=to_excel_bytes(pred_df[disp_cols_rf].round(4)),
                file_name=f"prediksi_rf_{datetime.now().strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )


# ═════════════════════════──────────────────────────────────────────────────
# HALAMAN 8: RINGKASAN & LAPORAN
# ═══════════════════════════════════════════════════════════════════════════
# Halaman ringkasan final untuk melihat status, cutoff, dan hasil penting.

elif page == t("page_summary"):
    st.markdown("## 📋 Ringkasan & Laporan")

    df       = st.session_state.get("df_final")
    mda_res_s= st.session_state.get("mda_result")
    rf_res_s = st.session_state.get("rf_results")
    ev_res_s = st.session_state.get("eval_results")

    if df is None:
        st.warning(t("warn_no_data"))
        st.stop()

    # Pipeline status
    st.markdown("### 🔄 Status Pipeline")
    status_rows = [
        ("Input Data",          "✅" if df is not None else "⬜", f"{len(df)} baris" if df is not None else "—"),
        ("Perhitungan Z\"-Score","✅" if "Z_Score" in df.columns else "⬜",
         f"{df['Z_Score'].notna().sum()} skor" if "Z_Score" in df.columns else "—"),
        ("Model MDA Baru",      "✅" if mda_res_s is not None else "⬜",
         f"c_opt={mda_res_s['c_opt']:.4f}" if mda_res_s else "—"),
        ("Evaluasi & Perbandingan","✅" if ev_res_s is not None else "⬜", "Selesai" if ev_res_s is not None else "—"),
        ("Random Forest",        "✅" if rf_res_s is not None else "⬜",
         f"{rf_res_s['n_estimators']} trees" if rf_res_s else "—"),
    ]
    st.dataframe(pd.DataFrame(status_rows, columns=["Step","Status","Detail"]),
                 use_container_width=True, hide_index=True)

    st.markdown("---")

    # Ringkasan cutoff
    st.markdown("### 1️⃣ Ringkasan Cutoff")
    cutoff_tbl = pd.DataFrame({
        "Zona": ["🟢 Sehat", "🟡 Grey Zone", "🔴 Distress"],
        "Altman Original": [f"Z\" > {ALTMAN_SAFE}", f"{ALTMAN_DISTRESS} < Z\" ≤ {ALTMAN_SAFE}", f"Z\" ≤ {ALTMAN_DISTRESS}"],
        "MDA Baru": [
            f"Z_MDA > {mda_res_s['c_high']:.4f}" if mda_res_s else "—",
            f"{mda_res_s['c_low']:.4f} ≤ Z_MDA ≤ {mda_res_s['c_high']:.4f}" if mda_res_s else "—",
            f"Z_MDA < {mda_res_s['c_low']:.4f}" if mda_res_s else "—",
        ],
        # Catatan: setelah normalisasi arah, Z tinggi = Sehat selalu berlaku
    })
    st.dataframe(cutoff_tbl, use_container_width=True, hide_index=True)

    if mda_res_s:
        coef_sum = mda_res_s["coef"]
        inter_sum = mda_res_s["intercept"]
        st.markdown(f"""
        <div class="mda-box">
        <b>Formula MDA Baru:</b><br>
        Z_MDA = {coef_sum.iloc[0]:.4f}·X₁ + {coef_sum.iloc[1]:.4f}·X₂ + {coef_sum.iloc[2]:.4f}·X₃ + {coef_sum.iloc[3]:.4f}·X₄ + ({inter_sum:.4f})<br>
        (vs Altman: Z" = 6.56·X₁ + 3.26·X₂ + 6.72·X₃ + 1.05·X₄)
        </div>
        """, unsafe_allow_html=True)

    # Distribusi zona
    if "Klasifikasi_Altman" in df.columns:
        st.markdown("### 2️⃣ Distribusi Zona")
        zona_labels = ["Sehat", "Grey Zone", "Distress"]
        n_total = len(df)

        cols_dist = st.columns(2 if "Klasifikasi_MDA" not in df.columns else 3)
        with cols_dist[0]:
            st.markdown("**Altman Original:**")
            for z in zona_labels:
                n = (df["Klasifikasi_Altman"]==z).sum()
                st.markdown(f"{'🟢' if z=='Sehat' else '🟡' if z=='Grey Zone' else '🔴'} **{z}**: {n} ({n/n_total*100:.1f}%)")
        if "Klasifikasi_MDA" in df.columns:
            with cols_dist[1]:
                st.markdown("**MDA Baru:**")
                for z in zona_labels:
                    n = (df["Klasifikasi_MDA"]==z).sum()
                    st.markdown(f"{'🟢' if z=='Sehat' else '🟡' if z=='Grey Zone' else '🔴'} **{z}**: {n} ({n/n_total*100:.1f}%)")

    # Top 10 risiko tertinggi
    if "Z_Score" in df.columns and "Ticker" in df.columns:
        st.markdown("### 3️⃣ 10 Perusahaan Risiko Tertinggi (Z\"-Score Terendah)")
        risk_cols = [c for c in ["Ticker","Nama_Perusahaan","Tahun","Z_Score","Klasifikasi_Altman",
                                  "Z_MDA","Klasifikasi_MDA","Kondisi_Aktual"] if c in df.columns]
        top_risk = df[risk_cols].dropna(subset=["Z_Score"]).sort_values("Z_Score").head(10).reset_index(drop=True)
        top_risk["Z_Score"] = top_risk["Z_Score"].round(4)
        if "Z_MDA" in top_risk.columns:
            top_risk["Z_MDA"] = top_risk["Z_MDA"].round(4)
        st.dataframe(top_risk, use_container_width=True, hide_index=True)

    # Download ringkasan
    st.markdown("---")
    st.markdown("### 📥 Unduh Ringkasan Lengkap")
    if st.button(t("btn_summary_excel"), type="primary"):
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as wr:
            cutoff_tbl.to_excel(wr, sheet_name="Cutoff_Summary", index=False)
            if "Klasifikasi_Altman" in df.columns:
                df.to_excel(wr, sheet_name="Full_Dataset", index=False)
            if "Z_Score" in df.columns:
                top_risk.to_excel(wr, sheet_name="Top10_Risk", index=False)
            if ev_res_s is not None:
                ev_num = ev_res_s.get("numeric", ev_res_s) if isinstance(ev_res_s, dict) else ev_res_s
                ev_num.to_excel(wr, sheet_name="Evaluasi_Model", index=False)
        st.download_button(
            t("btn_dl_summary"), data=buf.getvalue(),
            file_name=f"summary_report_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )


# ═══════════════════════════════════════════════════════════════════════════
# HALAMAN 9: KUALITAS DATA
# ═══════════════════════════════════════════════════════════════════════════
# Halaman untuk memeriksa kelengkapan, missing, dan deskriptif variabel.

elif page == t("page_quality"):
    st.markdown("## 🔍 Analisis Kualitas Data")

    df = st.session_state["df_final"]
    if df is None:
        st.warning(t("warn_no_data"))
        st.stop()

    st.markdown("### 1️⃣ Kelengkapan Data per Kolom")
    quality_df = compute_data_quality(df)
    st.dataframe(quality_df, use_container_width=True, hide_index=True)

    if not quality_df.empty:
        _col_pct = "Kelengkapan (%)"
        fig_q = px.bar(quality_df.sort_values(_col_pct),
                       x=_col_pct, y="Kolom", orientation="h",
                       color=_col_pct,
                       color_continuous_scale=["#e74c3c","#f39c12","#27ae60"],
                       title="Kelengkapan Data per Kolom (%)", range_x=[0, 100])
        fig_q.update_layout(height=400)
        st.plotly_chart(fig_q, use_container_width=True)

    st.markdown("### 2️⃣ Statistik Deskriptif Variabel Utama")
    num_cols_stat = [c for c in ["X1_WC_TA","X2_RE_TA","X3_EBIT_TA","X4_BVE_TL",
                                  "Z_Score","Z_MDA","NI_TA","CFO_TA","TL_TA"] if c in df.columns]
    if num_cols_stat:
        st.dataframe(df[num_cols_stat].describe().round(4).T, use_container_width=True)

    if "Tahun" in df.columns:
        st.markdown("### 3️⃣ Jumlah Data per Tahun")
        tahun_count = df.groupby("Tahun").agg(
            N_Baris=("Tahun","count"),
            N_Ticker=("Ticker","nunique") if "Ticker" in df.columns else ("Tahun","count"),
            N_Distress=("Ground_Truth","sum") if "Ground_Truth" in df.columns else ("Tahun","count"),
        ).reset_index()
        st.dataframe(tahun_count, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# HALAMAN 10: EXPORT DATA
# ═══════════════════════════════════════════════════════════════════════════
# Halaman untuk mengunduh semua hasil dan ringkasan dalam format Excel/CSV.

elif page == t("page_export"):
    st.markdown("## 📤 Export Data")

    df = st.session_state["df_final"]
    if df is None:
        st.warning(t("warn_no_data"))
        st.stop()

    tab_ex0, tab_ex1, tab_ex2, tab_ex3, tab_ex4 = st.tabs([
        "🎯 Prediksi Ketiga Model",
        "📊 Dataset Lengkap",
        "🏢 Ringkasan per Perusahaan",
        "📅 Ringkasan per Tahun",
        "🧪 Training & Testing Set",
    ])

    with tab_ex0:
        st.markdown("### 🎯 Prediksi Kondisi Keuangan — Ketiga Model")
        st.markdown("""
        <div class="info-box">
        Tab ini mengekspor hasil prediksi <b>ketiga model</b> untuk <b>seluruh perusahaan</b>
        di setiap tahun yang diinput. Kolom yang disertakan:<br>
        • <b>Altman Z"-Score</b> — nilai Z" dan klasifikasi 3-zona (Sehat / Grey Zone / Distress)<br>
        • <b>MDA Baru</b> — nilai Z_MDA dan klasifikasi 3-zona sesuai cutoff Indonesia<br>
        • <b>Random Forest</b> — prediksi kelas dan probabilitas Distress (tersedia setelah RF dilatih)<br>
        • <b>Ground Truth</b> — kondisi aktual berdasarkan 4 kriteria keuangan (label referensi)
        </div>
        """, unsafe_allow_html=True)

        # ── Bangun DataFrame prediksi ketiga model ────────────────────────────
        pred_cols_base = [c for c in [
            "Ticker", "Nama_Perusahaan", "Tahun",
        ] if c in df.columns]

        pred_cols_altman = [c for c in [
            "Z_Score", "Klasifikasi_Altman",
        ] if c in df.columns]

        pred_cols_mda = [c for c in [
            "Z_MDA", "Klasifikasi_MDA",
        ] if c in df.columns]

        pred_cols_rf = [c for c in [
            "Prediksi_RF", "Proba_RF_Distress", "RF_Split",
        ] if c in df.columns]

        pred_cols_gt = [c for c in [
            "K1_NI_2y", "K2_CFO_neg", "K3_TIE_lt1", "K4_EQ_neg",
            "Kriteria_Distress", "Kondisi_Aktual", "Ground_Truth",
        ] if c in df.columns]

        all_pred_cols = pred_cols_base + pred_cols_altman + pred_cols_mda + pred_cols_rf + pred_cols_gt
        df_pred = df[all_pred_cols].copy()

        # Tampilkan status kelengkapan tiap model
        has_altman = "Z_Score" in df.columns
        has_mda    = "Z_MDA" in df.columns
        has_rf     = "Prediksi_RF" in df.columns

        c_s1, c_s2, c_s3 = st.columns(3)
        c_s1.metric("Model Altman", "✅ Tersedia" if has_altman else "⬜ Belum",
                    f"{df['Z_Score'].notna().sum()} baris valid" if has_altman else 'Jalankan Z"-Score dulu')
        c_s2.metric("Model MDA Baru", "✅ Tersedia" if has_mda else "⬜ Belum",
                    f"{df['Z_MDA'].notna().sum()} baris valid" if has_mda else "Jalankan MDA dulu")
        c_s3.metric("Random Forest", "✅ Tersedia" if has_rf else "⬜ Belum",
                    f"{df['Prediksi_RF'].notna().sum()} baris valid" if has_rf else "Latih RF dulu")

        if not has_rf:
            st.warning("⚠️ Prediksi Random Forest belum tersedia. Jalankan halaman **Random Forest** terlebih dahulu untuk melengkapi export ini.")

        st.markdown(f"**Total data:** {len(df_pred)} baris × {len(df_pred.columns)} kolom")

        # ── Roundingkolom numerik ─────────────────────────────────────────────
        for c in ["Z_Score", "Z_MDA", "Proba_RF_Distress"]:
            if c in df_pred.columns:
                df_pred[c] = df_pred[c].round(4)

        st.dataframe(df_pred, use_container_width=True, height=420)

        # ── Ringkasan distribusi per model ────────────────────────────────────
        st.markdown("#### 📊 Distribusi Klasifikasi per Model")
        zona_labels = ["Sehat", "Grey Zone", "Distress"]
        dist_rows = []
        for zona in zona_labels:
            row = {"Zona": zona}
            if has_altman and "Klasifikasi_Altman" in df_pred.columns:
                n = (df_pred["Klasifikasi_Altman"] == zona).sum()
                row["Altman (n)"]  = n
                row["Altman (%)"]  = f"{n/len(df_pred)*100:.1f}%"
            if has_mda and "Klasifikasi_MDA" in df_pred.columns:
                n = (df_pred["Klasifikasi_MDA"] == zona).sum()
                row["MDA Baru (n)"] = n
                row["MDA Baru (%)"] = f"{n/len(df_pred)*100:.1f}%"
            if has_rf and "Prediksi_RF" in df_pred.columns:
                n = (df_pred["Prediksi_RF"] == zona).sum()
                row["Random Forest (n)"] = n
                row["Random Forest (%)"] = f"{n/len(df_pred)*100:.1f}%"
            dist_rows.append(row)
        if dist_rows:
            st.dataframe(pd.DataFrame(dist_rows), use_container_width=True, hide_index=True)

        # ── Download ──────────────────────────────────────────────────────────
        st.markdown("---")

        def to_pred_excel(df_p):
            """Excel multi-sheet: sheet per model + sheet gabungan."""
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                # Sheet 1 — Gabungan Ketiga Model
                df_p.to_excel(writer, sheet_name="Prediksi Ketiga Model", index=False)
                # Sheet 2 — Altman
                if has_altman:
                    cols_alt = [c for c in pred_cols_base + pred_cols_altman + pred_cols_gt if c in df_p.columns]
                    df_p[cols_alt].to_excel(writer, sheet_name="Altman Z-Score", index=False)
                # Sheet 3 — MDA Baru
                if has_mda:
                    cols_mda = [c for c in pred_cols_base + pred_cols_mda + pred_cols_gt if c in df_p.columns]
                    df_p[cols_mda].to_excel(writer, sheet_name="MDA Baru", index=False)
                # Sheet 4 — Random Forest
                if has_rf:
                    cols_rf = [c for c in pred_cols_base + pred_cols_rf + pred_cols_gt if c in df_p.columns]
                    df_p[cols_rf].to_excel(writer, sheet_name="Random Forest", index=False)
            return buf.getvalue()

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "⬇️ Download Prediksi Ketiga Model (Excel, 4 sheet)",
                data=to_pred_excel(df_pred),
                file_name=f"prediksi_ketiga_model_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
            )
        with col_dl2:
            st.download_button(
                "⬇️ Download CSV (gabungan)",
                data=to_csv_bytes(df_pred),
                file_name=f"prediksi_ketiga_model_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )
        st.caption("ℹ️ File Excel berisi 4 sheet: 'Prediksi Ketiga Model' (gabungan), 'Altman Z-Score', 'MDA Baru', dan 'Random Forest' (masing-masing model).")

    with tab_ex1:
        st.markdown("### 📊 Export Dataset Lengkap")
        all_cols = df.columns.tolist()
        default_export_cols = [c for c in [
            "Ticker","Nama_Perusahaan","Tahun",
            "X1_WC_TA","X2_RE_TA","X3_EBIT_TA","X4_BVE_TL",
            "Z_Score","Klasifikasi_Altman",
            "Z_MDA","Klasifikasi_MDA",
            "K1_NI_2y","K2_CFO_neg","K3_TIE_lt1","K4_EQ_neg",
            "Kriteria_Distress","Kondisi_Aktual","Ground_Truth",
        ] if c in all_cols]
        selected_cols = st.multiselect("Pilih kolom:", all_cols, default=default_export_cols)
        df_export = df[selected_cols] if selected_cols else df

        col1, col2 = st.columns(2)
        with col1:
            st.download_button("⬇️ Download Excel (.xlsx)", data=to_excel_bytes(df_export),
                               file_name=f"altman_mda_properti_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               type="primary")
        with col2:
            st.download_button("⬇️ Download CSV", data=to_csv_bytes(df_export),
                               file_name=f"altman_mda_properti_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                               mime="text/csv")
        st.dataframe(df_export.head(20), use_container_width=True)

    with tab_ex2:
        st.markdown("### 📋 Ringkasan per Perusahaan")
        if "Ticker" in df.columns and "Z_Score" in df.columns:
            agg_d = {"Z_Score": ["mean","min","max","std"]}
            if "Z_MDA" in df.columns: agg_d["Z_MDA"] = ["mean","min","max"]
            if "Klasifikasi_Altman" in df.columns:
                agg_d["Klasifikasi_Altman"] = lambda x: x.value_counts().index[0] if len(x.value_counts()) > 0 else "—"
            if "Ground_Truth" in df.columns: agg_d["Ground_Truth"] = "max"
            summary_co = df.groupby("Ticker").agg(agg_d).round(4)
            summary_co.columns = ["_".join(c) if isinstance(c,tuple) else c for c in summary_co.columns]
            summary_co = summary_co.reset_index()
            if "Nama_Perusahaan" in df.columns:
                nm = df.groupby("Ticker")["Nama_Perusahaan"].first()
                summary_co = summary_co.merge(nm.reset_index(), on="Ticker", how="left")
            st.dataframe(summary_co, use_container_width=True)
            col1, col2 = st.columns(2)
            with col1:
                st.download_button("⬇️ Download Excel", data=to_excel_bytes(summary_co),
                                   file_name=f"ringkasan_perusahaan_{datetime.now().strftime('%Y%m%d')}.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            with col2:
                st.download_button("⬇️ Download CSV", data=to_csv_bytes(summary_co),
                                   file_name=f"ringkasan_perusahaan_{datetime.now().strftime('%Y%m%d')}.csv",
                                   mime="text/csv")

    with tab_ex3:
        st.markdown("### 📈 Ringkasan per Tahun")
        if "Tahun" in df.columns and "Z_Score" in df.columns:
            summary_yr = df.groupby("Tahun").agg(
                N_Perusahaan=("Ticker","nunique"),
                Z_Mean=("Z_Score","mean"), Z_Median=("Z_Score","median"),
                Z_Std=("Z_Score","std"), Z_Min=("Z_Score","min"), Z_Max=("Z_Score","max"),
            )
            if "Z_MDA" in df.columns:
                z_mda_yr = df.groupby("Tahun").agg(ZMDA_Mean=("Z_MDA","mean"))
                summary_yr = summary_yr.join(z_mda_yr)
            if "Klasifikasi_Altman" in df.columns:
                cls_cnt = df.groupby(["Tahun","Klasifikasi_Altman"]).size().unstack(fill_value=0)
                summary_yr = summary_yr.join(cls_cnt)
            if "Ground_Truth" in df.columns:
                gt_cnt = df.groupby("Tahun")["Ground_Truth"].sum().rename("N_GT_Distress")
                summary_yr = summary_yr.join(gt_cnt)
            summary_yr = summary_yr.reset_index().round(4)
            st.dataframe(summary_yr, use_container_width=True)
            col1, col2 = st.columns(2)
            with col1:
                st.download_button("⬇️ Download Excel", data=to_excel_bytes(summary_yr),
                                   file_name=f"ringkasan_tahun_{datetime.now().strftime('%Y%m%d')}.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            with col2:
                st.download_button("⬇️ Download CSV", data=to_csv_bytes(summary_yr),
                                   file_name=f"ringkasan_tahun_{datetime.now().strftime('%Y%m%d')}.csv",
                                   mime="text/csv")

    with tab_ex4:
        st.markdown("### 🧪 Export Training & Testing Set")
        df_tr = st.session_state.get("df_train")
        df_te = st.session_state.get("df_test")

        if df_tr is None or df_te is None:
            st.warning("⚠️ Split belum dilakukan. Jalankan halaman **MDA — Model Koefisien Baru** terlebih dahulu.")
        else:
            tr_pct = st.session_state.get("train_pct_used", "-")
            te_pct = st.session_state.get("test_pct_used",  "-")
            st.markdown(f"**Split:** Training {tr_pct}% ({len(df_tr)} baris) | Testing {te_pct}% ({len(df_te)} baris)")
            col_tr, col_te = st.columns(2)
            with col_tr:
                st.markdown(f"#### Training Set ({len(df_tr)} baris)")
                st.dataframe(df_tr.head(10), use_container_width=True)
                st.download_button("⬇️ Training Set (Excel)", data=to_excel_bytes(df_tr),
                                   file_name=f"training_set_{tr_pct}pct_{datetime.now().strftime('%Y%m%d')}.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            with col_te:
                st.markdown(f"#### Testing Set ({len(df_te)} baris)")
                st.dataframe(df_te.head(10), use_container_width=True)
                st.download_button("⬇️ Testing Set (Excel)", data=to_excel_bytes(df_te),
                                   file_name=f"testing_set_{te_pct}pct_{datetime.now().strftime('%Y%m%d')}.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    if st.session_state.get("eval_results") is not None:
        st.markdown("---")
        st.markdown("### 🎯 Export Hasil Evaluasi Model")
        ev = st.session_state["eval_results"]
        # Dukung format lama (DataFrame) dan format baru (dict)
        if isinstance(ev, dict):
            eval_df_display = ev.get("display", pd.DataFrame())
            eval_df_numeric = ev.get("numeric", eval_df_display)
        else:
            eval_df_display = ev
            eval_df_numeric = ev

        st.dataframe(eval_df_display, use_container_width=True, hide_index=True)
        st.caption("ℹ️ File Excel berisi 2 sheet: 'Perbandingan Model' (angka) dan 'Perbandingan Model (Tampilan)' (format 4 desimal).")

        # Buat Excel multi-sheet
        def to_eval_excel(df_num, df_disp):
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                df_num.to_excel(writer,  sheet_name="Perbandingan Model",            index=False)
                df_disp.to_excel(writer, sheet_name="Perbandingan Model (Tampilan)", index=False)
            return buf.getvalue()

        col1, col2 = st.columns(2)
        with col1:
            st.download_button("⬇️ Evaluasi Excel (multi-sheet)",
                               data=to_eval_excel(eval_df_numeric, eval_df_display),
                               file_name=f"evaluasi_model_{datetime.now().strftime('%Y%m%d')}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        with col2:
            st.download_button("⬇️ Evaluasi CSV", data=to_csv_bytes(eval_df_numeric),
                               file_name=f"evaluasi_model_{datetime.now().strftime('%Y%m%d')}.csv",
                               mime="text/csv")

    st.markdown("""
    <div class="info-box">
    💡 <b>Tips Ekspor:</b> Unduh sebagai <b>Excel</b> untuk kontrol format penuh.
    Semua ekspor mencakup label klasifikasi Altman, klasifikasi MDA Baru, ground truth,
    dan komponen rasio keuangan.
    </div>
    """, unsafe_allow_html=True)
