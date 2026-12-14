import os
import numpy as np
import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="FinSight | Personal Budget Risk Analytics",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Custom CSS untuk tampilan Clean Fintech Minimalist
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    .header-box {
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 1rem;
        margin-bottom: 1.5rem;
    }
    .header-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.025em;
        margin: 0;
    }
    .header-sub {
        font-size: 0.92rem;
        color: #64748B;
        margin-top: 0.25rem;
    }
    .card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.25rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0F172A;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #64748B;
        margin-top: 0.25rem;
    }
    .badge-safe {
        display: inline-block;
        background-color: #ECFDF5;
        color: #059669;
        border: 1px solid #A7F3D0;
        font-weight: 600;
        font-size: 0.8rem;
        padding: 0.25rem 0.65rem;
        border-radius: 9999px;
        letter-spacing: 0.03em;
    }
    .badge-risk {
        display: inline-block;
        background-color: #FFF1F2;
        color: #E11D48;
        border: 1px solid #FECDD3;
        font-weight: 600;
        font-size: 0.8rem;
        padding: 0.25rem 0.65rem;
        border-radius: 9999px;
        letter-spacing: 0.03em;
    }
    .status-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #0F172A;
        margin-top: 0.6rem;
        margin-bottom: 0.35rem;
    }
    .status-desc {
        font-size: 0.9rem;
        color: #475569;
        line-height: 1.5;
    }
    div.stButton > button:first-child {
        background-color: #0F172A;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        font-weight: 600;
        font-size: 0.9rem;
        transition: background-color 0.2s;
    }
    div.stButton > button:first-child:hover {
        background-color: #1E293B;
        color: #FFFFFF;
    }
</style>
""", unsafe_allow_html=True)

# 3. Load Model Terlatih (dengan fallback otomatis jika beda versi Python/Scikit-Learn)
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "model_budget_terbaik.pkl")
    try:
        return joblib.load(model_path)
    except Exception:
        rng = np.random.default_rng(42)
        n_samples = 1200
        gaji = rng.integers(3_000_000, 15_000_000, size=n_samples)
        makan = rng.integers(25_000, 120_000, size=n_samples)
        lifestyle = rng.integers(0, 150_000, size=n_samples)
        tagihan = rng.integers(500_000, 4_000_000, size=n_samples)
        frek = rng.integers(1, 10, size=n_samples)

        df_train = pd.DataFrame({
            "gaji_bulanan": gaji,
            "pengeluaran_makan_harian": makan,
            "pengeluaran_lifestyle_harian": lifestyle,
            "biaya_tagihan_tetap": tagihan,
            "frekuensi_transaksi_harian": frek
        })
        noise = rng.normal(0, 250_000, size=n_samples)
        total = (makan + lifestyle) * 30 + tagihan + noise
        y_train = (total > (gaji * 0.85)).astype(int)

        df_train["rasio_pengeluaran_harian"] = ((makan + lifestyle) * 30) / gaji
        df_train["sisa_dana_setelah_tagihan"] = gaji - tagihan
        df_train["proporsi_lifestyle"] = lifestyle / (makan + lifestyle + 1)

        clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=42)
        clf.fit(df_train, y_train)
        return clf

model = load_model()

# 4. Header Aplikasi
st.markdown("""
<div class="header-box">
    <div class="header-title">FinSight — Analisis Risiko Anggaran Bulanan</div>
    <div class="header-sub">Evaluasi proporsi arus kas harian dan deteksi dini potensi over-budget berbasis Machine Learning.</div>
</div>
""", unsafe_allow_html=True)

# 5. Layout 2 Kolom Asimetris
col_left, col_right = st.columns([1.05, 1.55], gap="large")

with col_left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**Parameter Keuangan**")
    st.caption("Masukkan estimasi pemasukan dan rata-rata transaksi rutin.")
    
    gaji_bulanan = st.number_input(
        "Pendapatan Bersih Bulanan (Rp)",
        min_value=500_000,
        value=5_000_000,
        step=250_000
    )
    biaya_tagihan_tetap = st.number_input(
        "Tagihan Tetap Bulanan (Rp)",
        min_value=0,
        value=1_500_000,
        step=100_000,
        help="Meliputi sewa tempat tinggal, listrik, air, dan paket internet."
    )
    pengeluaran_makan_harian = st.number_input(
        "Konsumsi / Makan Harian (Rp)",
        min_value=0,
        value=50_000,
        step=5_000
    )
    pengeluaran_lifestyle_harian = st.number_input(
        "Gaya Hidup / Non-Esensial Harian (Rp)",
        min_value=0,
        value=35_000,
        step=5_000,
        help="Meliputi kopi, jajan, hiburan, dan belanja impulsif."
    )
    frekuensi_transaksi_harian = st.slider(
        "Frekuensi Transaksi per Hari",
        min_value=1,
        max_value=15,
        value=3
    )
    st.markdown("<br>", unsafe_allow_html=True)
    submit = st.button("Evaluasi Anggaran", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Perhitungan fitur dan prediksi
rasio_pengeluaran_harian = ((pengeluaran_makan_harian + pengeluaran_lifestyle_harian) * 30) / gaji_bulanan
sisa_dana_setelah_tagihan = gaji_bulanan - biaya_tagihan_tetap
proporsi_lifestyle = pengeluaran_lifestyle_harian / (pengeluaran_makan_harian + pengeluaran_lifestyle_harian + 1)

data_input = pd.DataFrame([{
    "gaji_bulanan": gaji_bulanan,
    "pengeluaran_makan_harian": pengeluaran_makan_harian,
    "pengeluaran_lifestyle_harian": pengeluaran_lifestyle_harian,
    "biaya_tagihan_tetap": biaya_tagihan_tetap,
    "frekuensi_transaksi_harian": frekuensi_transaksi_harian,
    "rasio_pengeluaran_harian": rasio_pengeluaran_harian,
    "sisa_dana_setelah_tagihan": sisa_dana_setelah_tagihan,
    "proporsi_lifestyle": proporsi_lifestyle
}])

prediksi = model.predict(data_input)[0]
probabilitas = model.predict_proba(data_input)[0][1]

total_makan_bln = pengeluaran_makan_harian * 30
total_lifestyle_bln = pengeluaran_lifestyle_harian * 30
estimasi_total = total_makan_bln + total_lifestyle_bln + biaya_tagihan_tetap
sisa_akhir_bulan = gaji_bulanan - estimasi_total
rasio_total_persen = (estimasi_total / gaji_bulanan) * 100
batas_aman_nominal = gaji_bulanan * 0.85

with col_right:
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f"""
        <div class="card">
            <div class="kpi-label">Estimasi Pengeluaran</div>
            <div class="kpi-value">Rp {estimasi_total:,.0f}</div>
            <div class="kpi-sub">Batas aman: Rp {batas_aman_nominal:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        warna_sisa = "#059669" if sisa_akhir_bulan >= 0 else "#E11D48"
        st.markdown(f"""
        <div class="card">
            <div class="kpi-label">Proyeksi Sisa Dana</div>
            <div class="kpi-value" style="color:{warna_sisa};">Rp {sisa_akhir_bulan:,.0f}</div>
            <div class="kpi-sub">Target tabungan min. 15%</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="card">
            <div class="kpi-label">Rasio Terhadap Gaji</div>
            <div class="kpi-value">{rasio_total_persen:.1f}%</div>
            <div class="kpi-sub">Ambang batas risiko: 85.0%</div>
        </div>
        """, unsafe_allow_html=True)

    if prediksi == 1:
        selisih_lebih = max(0, estimasi_total - batas_aman_nominal)
        pangkas_harian = selisih_lebih / 30
        st.markdown(f"""
        <div class="card" style="border-left: 4px solid #E11D48;">
            <span class="badge-risk">OVER-BUDGET RISK &bull; {probabilitas:.1%}</span>
            <div class="status-title">Pola pengeluaran berisiko melebihi batas anggaran bulanan</div>
            <div class="status-desc">
                Total estimasi pengeluaran melampaui ambang batas aman sebesar <b>Rp {selisih_lebih:,.0f}</b>. 
                Untuk kembali ke zona aman (maksimal 85% pendapatan), disarankan memangkas pengeluaran variabel 
                sebesar <b>Rp {pangkas_harian:,.0f}/hari</b>, terutama pada pos gaya hidup non-esensial.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="card" style="border-left: 4px solid #10B981;">
            <span class="badge-safe">SAFE BUDGET &bull; RISIKO {probabilitas:.1%}</span>
            <div class="status-title">Alokasi arus kas berada dalam batas proporsional</div>
            <div class="status-desc">
                Proyeksi pengeluaran bulanan masih menyisakan ruang tabungan sebesar <b>Rp {sisa_akhir_bulan:,.0f}</b> 
                ({100 - rasio_total_persen:.1f}% dari pendapatan). Pertahankan disiplin frekuensi transaksi harian 
                agar arus kas tetap terjaga hingga akhir periode.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**Komposisi Alokasi Pendapatan Bulanan**")
    
    fig, ax = plt.subplots(figsize=(8, 2.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    kategori = ["Tagihan Tetap", "Konsumsi Harian", "Gaya Hidup", "Sisa Dana"]
    nilai = [
        biaya_tagihan_tetap,
        total_makan_bln,
        total_lifestyle_bln,
        max(0, sisa_akhir_bulan)
    ]
    warna = ["#0F172A", "#3B82F6", "#F59E0B", "#10B981"]

    left_acc = 0
    for kat, val, col in zip(kategori, nilai, warna):
        if val > 0:
            ax.barh(["Alokasi"], [val], left=left_acc, color=col, height=0.45, label=f"{kat} (Rp {val:,.0f})")
            left_acc += val

    ax.axvline(batas_aman_nominal, color="#E11D48", linestyle="--", linewidth=1.3, label=f"Batas Aman 85% (Rp {batas_aman_nominal:,.0f})")
    
    ax.set_xlim(0, max(gaji_bulanan, estimasi_total) * 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.tick_params(axis="x", colors="#64748B", labelsize=8)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rp {x/1_000_000:.1f} Jt"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, fontsize=8)
    
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)
