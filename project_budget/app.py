import os
import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier

st.set_page_config(
    page_title="FinSight | Personal Budget Risk Analytics",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1180px; }
    .header-box { border-bottom: 1px solid #E2E8F0; padding-bottom: 1rem; margin-bottom: 1.5rem; }
    .header-title { font-size: 1.65rem; font-weight: 700; color: #0F172A; letter-spacing: -0.025em; margin: 0; }
    .header-sub { font-size: 0.92rem; color: #64748B; margin-top: 0.25rem; }
    .card {
        background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 1.25rem; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); margin-bottom: 1rem;
    }
    .kpi-label { font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: #64748B; margin-bottom: 0.35rem; }
    .kpi-value { font-size: 1.4rem; font-weight: 700; color: #0F172A; }
    .kpi-sub { font-size: 0.8rem; color: #64748B; margin-top: 0.25rem; }
    .badge-safe {
        display: inline-block; background-color: #ECFDF5; color: #059669; border: 1px solid #A7F3D0;
        font-weight: 600; font-size: 0.8rem; padding: 0.25rem 0.65rem; border-radius: 9999px;
    }
    .badge-risk {
        display: inline-block; background-color: #FFF1F2; color: #E11D48; border: 1px solid #FECDD3;
        font-weight: 600; font-size: 0.8rem; padding: 0.25rem 0.65rem; border-radius: 9999px;
    }
    .status-title { font-size: 1.1rem; font-weight: 600; color: #0F172A; margin-top: 0.6rem; margin-bottom: 0.35rem; }
    .status-desc { font-size: 0.9rem; color: #475569; line-height: 1.5; }
    div.stButton > button:first-child {
        background-color: #0F172A; color: #FFFFFF; border: none; border-radius: 8px;
        padding: 0.6rem 1rem; font-weight: 600; font-size: 0.9rem;
    }
    div.stButton > button:first-child:hover { background-color: #1E293B; color: #FFFFFF; }
</style>
""", unsafe_allow_html=True)

FEATURE_COLS = [
    "Income", "Age", "Dependents",
    "Rent", "Loan_Repayment", "Utilities",
    "Groceries", "Eating_Out", "Entertainment",
    "rasio_kebutuhan_tetap", "rasio_lifestyle", "sisa_setelah_tetap"
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

def find_file(filename):
    for folder in (BASE_DIR, ROOT_DIR, "."):
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    return filename

@st.cache_resource
def load_model():
    try:
        return joblib.load(find_file("model_budget_terbaik.pkl"))
    except Exception:
        df = pd.read_csv(find_file("data finance.csv"))
        expense_cols = [
            "Rent", "Loan_Repayment", "Insurance", "Groceries", "Transport",
            "Eating_Out", "Entertainment", "Utilities", "Healthcare", "Education", "Miscellaneous"
        ]
        df["target"] = (df[expense_cols].sum(axis=1) / df["Income"] > 0.80).astype(int)
        df["rasio_kebutuhan_tetap"] = (df["Rent"] + df["Loan_Repayment"] + df["Utilities"]) / df["Income"]
        df["rasio_lifestyle"] = (df["Eating_Out"] + df["Entertainment"]) / df["Income"]
        df["sisa_setelah_tetap"] = df["Income"] - (df["Rent"] + df["Loan_Repayment"] + df["Utilities"])
        model = GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, random_state=42)
        model.fit(df[FEATURE_COLS], df["target"])
        return model


model = load_model()

st.markdown("""
<div class="header-box">
    <div class="header-title">FinSight — Analisis Risiko Anggaran Bulanan</div>
    <div class="header-sub">Deteksi dini risiko over-budget berbasis Gradient Boosting Classifier pada dataset publik keuangan personal (Kaggle, n = 20.000).</div>
</div>
""", unsafe_allow_html=True)

col_left, col_right = st.columns([1.05, 1.55], gap="large")

with col_left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**Parameter Profil Keuangan**")
    st.caption("Masukkan pendapatan, demografi, dan pengeluaran utama bulanan (satuan mata uang dataset / konsisten).")

    income = st.number_input("Pendapatan Bulanan (Income)", min_value=1000.0, value=45000.0, step=1000.0)
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Usia (Age)", min_value=18, max_value=80, value=30, step=1)
    with c2:
        dependents = st.number_input("Tanggungan (Dependents)", min_value=0, max_value=10, value=1, step=1)

    rent = st.number_input("Sewa / Tempat Tinggal (Rent)", min_value=0.0, value=10000.0, step=500.0)
    loan = st.number_input("Cicilan / Pinjaman (Loan Repayment)", min_value=0.0, value=2000.0, step=500.0)
    utilities = st.number_input("Tagihan Utilitas (Utilities)", min_value=0.0, value=2500.0, step=250.0)
    groceries = st.number_input("Belanja Pokok (Groceries)", min_value=0.0, value=5500.0, step=500.0)
    eating_out = st.number_input("Makan di Luar (Eating Out)", min_value=0.0, value=1800.0, step=200.0)
    entertainment = st.number_input("Hiburan / Lifestyle (Entertainment)", min_value=0.0, value=1500.0, step=200.0)

    st.markdown("<br>", unsafe_allow_html=True)
    st.button("Evaluasi Anggaran", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

rasio_kebutuhan_tetap = (rent + loan + utilities) / income
rasio_lifestyle = (eating_out + entertainment) / income
sisa_setelah_tetap = income - (rent + loan + utilities)

data_input = pd.DataFrame([{
    "Income": income,
    "Age": age,
    "Dependents": dependents,
    "Rent": rent,
    "Loan_Repayment": loan,
    "Utilities": utilities,
    "Groceries": groceries,
    "Eating_Out": eating_out,
    "Entertainment": entertainment,
    "rasio_kebutuhan_tetap": rasio_kebutuhan_tetap,
    "rasio_lifestyle": rasio_lifestyle,
    "sisa_setelah_tetap": sisa_setelah_tetap
}])[FEATURE_COLS]

prediksi = model.predict(data_input)[0]
probabilitas = model.predict_proba(data_input)[0][1]

total_tetap = rent + loan + utilities
total_lifestyle = eating_out + entertainment
total_input_pengeluaran = total_tetap + groceries + total_lifestyle
sisa_dari_input = income - total_input_pengeluaran
rasio_input_persen = (total_input_pengeluaran / income) * 100
batas_aman = income * 0.80

with col_right:
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f"""
        <div class="card">
            <div class="kpi-label">Total Pos Utama</div>
            <div class="kpi-value">{total_input_pengeluaran:,.0f}</div>
            <div class="kpi-sub">Batas aman 80%: {batas_aman:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        warna_sisa = "#059669" if sisa_dari_input >= 0 else "#E11D48"
        st.markdown(f"""
        <div class="card">
            <div class="kpi-label">Sisa Dana (Pos Utama)</div>
            <div class="kpi-value" style="color:{warna_sisa};">{sisa_dari_input:,.0f}</div>
            <div class="kpi-sub">Target tabungan min. 20%</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="card">
            <div class="kpi-label">Rasio Pos Utama</div>
            <div class="kpi-value">{rasio_input_persen:.1f}%</div>
            <div class="kpi-sub">Ambang batas risiko: 80.0%</div>
        </div>
        """, unsafe_allow_html=True)

    if prediksi == 1:
        st.markdown(f"""
        <div class="card" style="border-left: 4px solid #E11D48;">
            <span class="badge-risk">OVER-BUDGET RISK &bull; {probabilitas:.1%}</span>
            <div class="status-title">Pola pengeluaran berisiko melampaui 80% pendapatan</div>
            <div class="status-desc">
                Model Gradient Boosting mendeteksi risiko tinggi berdasarkan kombinasi rasio kebutuhan tetap
                (<b>{rasio_kebutuhan_tetap*100:.1f}%</b>) dan rasio gaya hidup (<b>{rasio_lifestyle*100:.1f}%</b>).
                Disarankan meninjau ulang beban tetap serta menekan pos <i>Eating Out</i> dan <i>Entertainment</i>.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="card" style="border-left: 4px solid #10B981;">
            <span class="badge-safe">SAFE BUDGET &bull; RISIKO {probabilitas:.1%}</span>
            <div class="status-title">Alokasi arus kas berada dalam batas proporsional</div>
            <div class="status-desc">
                Kombinasi kebutuhan tetap (<b>{rasio_kebutuhan_tetap*100:.1f}%</b>) dan gaya hidup
                (<b>{rasio_lifestyle*100:.1f}%</b>) dinilai sehat terhadap pendapatan dan jumlah tanggungan.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**Komposisi Alokasi Pendapatan Bulanan**")
    fig, ax = plt.subplots(figsize=(8, 2.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    kategori = ["Beban Tetap", "Groceries", "Lifestyle", "Sisa Dana"]
    nilai = [total_tetap, groceries, total_lifestyle, max(0, sisa_dari_input)]
    warna = ["#0F172A", "#3B82F6", "#F59E0B", "#10B981"]

    left_acc = 0
    for kat, val, col in zip(kategori, nilai, warna):
        if val > 0:
            ax.barh(["Alokasi"], [val], left=left_acc, color=col, height=0.45, label=f"{kat} ({val:,.0f})")
            left_acc += val

    ax.axvline(batas_aman, color="#E11D48", linestyle="--", linewidth=1.3, label=f"Batas Aman 80% ({batas_aman:,.0f})")
    ax.set_xlim(0, max(income, total_input_pengeluaran) * 1.05)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.tick_params(axis="x", colors="#64748B", labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)
