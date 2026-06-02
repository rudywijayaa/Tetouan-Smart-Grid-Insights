import streamlit as st
import joblib
import numpy as np
import pandas as pd
import base64
import os

# ---------- Konfigurasi Halaman Premium ----------
st.set_page_config(
    page_title='Tetouan Power Grid | Analytics Dashboard',
    page_icon=':bolt:',
    layout='centered',
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- SUNTIKAN UI DESIGN CUSTOM CSS ----------
st.markdown("""
    <style>
    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
    }
    label, .stWidgetLabel, div[data-testid="stWidgetLabel"] p {
        background-color: transparent !important;
        color: #334155 !important;
        font-weight: 500 !important;
    }
    div[data-baseweb="input"], div[data-baseweb="select"], .stSelectbox div, input[type="number"] {
        background-color: #FFFFFF !important;
    }
    input, role[textbox], div[data-baseweb="select"] {
        color: #0F172A !important;
    }
    header, [data-testid="stHeader"], #MainMenu, footer {
        display: none !important;
        visibility: hidden !important;
    }
    .main-title {
        font-size: 34px; font-weight: 800; color: #004BAC !important; text-align: center; margin: 0;
    }
    .subtitle {
        font-size: 15px; color: #64748B !important; text-align: center; margin-top: 8px; margin-bottom: 25px;
    }
    
    /* ================= PERBAIKAN TOMBOL UTAMA (MENJADI BIRU) ================= */
    div.stButton > button:first-child {
        background-color: #004BAC !important; /* Warna biru sesuai tema judul */
        color: #FFFFFF !important;
        border: none !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        transition: background-color 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #1D4ED8 !important; /* Warna biru lebih terang saat kursor di atasnya */
        color: #FFFFFF !important;
    }

    .result-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        padding: 30px; border-radius: 16px; color: #FFFFFF !important; text-align: center; margin-top: 25px;
    }
    .result-value {
        font-size: 46px; font-weight: 800; color: #FFFFFF !important; margin: 0;
    }
    
    /* ================= PERBAIKAN JARAK MARGIN EXPANDER ================= */
    .custom-margin-expander {
        margin-top: 35px !important; /* Memberikan space longgar antara card prediksi dan expander */
        display: block;
    }
    </style>
""", unsafe_allow_html=True)

# ---------- MUAT ARTEFAK MODEL ----------
@st.cache_resource
def load_artefak():
    model_path  = os.path.join(CURRENT_DIR, 'regresi_berganda.pkl') 
    scaler_path = os.path.join(CURRENT_DIR, 'scaler.pkl')
    
    FITUR_FALLBACK = ['Temperature', 'Humidity', 'Wind Speed', 'general diffuse flows', 
                      'diffuse flows', 'Hour_Sin', 'Hour_Cos', 'Is_Weekend', 'Lag_1', 'Lag_2']
    
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler, FITUR_FALLBACK

try:
    model, scaler, FITUR_DEFAULT = load_artefak()
    model_loaded = True
except Exception as e:
    model_loaded = False
    error_msg = str(e)

# ---------- HEADER BRANDING ----------
st.markdown('<div class="main-title">⚡ Tetouan Smart Grid Insights</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Sistem Prediksi Real-Time Beban Konsumsi Daya Listrik — Wilayah Zone 1</div>', unsafe_allow_html=True)

# ---------- FORM INPUT INTERFASE ----------
st.markdown("### 📊 1. Parameter Kondisi Cuaca Aktual")
col1, col2, col3 = st.columns(3)
with col1:
    temperature = st.number_input('Temperatur Udara (°C)', min_value=0.0, max_value=50.0, value=5.9, step=0.000001)
with col2:
    humidity = st.number_input('Kelembapan Udara (%)', min_value=10.0, max_value=100.0, value=75.7, step=0.000001)
with col3:
    wind_speed = st.number_input('Kecepatan Angin (m/s)', min_value=0.0, max_value=20.0, value=0.08, step=0.000001)

col_rad1, col_rad2 = st.columns(2)
with col_rad1:
    gen_diffuse = st.number_input('Aliran Radiasi Difus Umum (General Diffuse Flows)', min_value=0.0, max_value=1000.0, value=0.04, step=0.000001)
with col_rad2:
    diffuse = st.number_input('Aliran Radiasi Difus Spesifik (Diffuse Flows)', min_value=0.0, max_value=1000.0, value=0.08, step=0.000001)


st.markdown("### 🕒 2. Pengaturan Parameter Waktu & Histori")
col4, col5 = st.columns(2)
with col4:
    jam_pilihan = st.selectbox(
        'Jam Operasional Distribusi', 
        options=list(range(24)), 
        format_func=lambda x: f"Jam {x:02d}:00 (Otomatis Menghitung Sin/Cos)"
    )
with col5:
    day_type = st.selectbox('Kategori Hari Kerja', ['Akhir Pekan / Hari Libur (Weekend)', 'Hari Kerja Terjadwal (Weekday)'])

col_lag1, col_lag2 = st.columns(2)
with col_lag1:
    lag_1_val = st.number_input('Variabel Historis Lag_1 (kW)', min_value=1000.0, max_value=60000.0, value=26624.81, step=0.01)
with col_lag2:
    lag_2_val = st.number_input('Variabel Historis Lag_2 (kW)', min_value=1000.0, max_value=60000.0, value=27335.70, step=0.01)

# ---------- AUTOMATIC CYCLICAL ENCODING CONVERSION ----------
hour_sin = np.sin(2 * np.pi * jam_pilihan / 24.0)
hour_cos = np.cos(2 * np.pi * jam_pilihan / 24.0)
is_weekend_val = 1 if 'Weekend' in day_type else 0

input_data_dict = {
    'Temperature': temperature,
    'Humidity': humidity,
    'Wind Speed': wind_speed,
    'general diffuse flows': gen_diffuse,
    'diffuse flows': diffuse,
    'Hour_Sin': hour_sin,
    'Hour_Cos': hour_cos,
    'Is_Weekend': is_weekend_val,
    'Lag_1': lag_1_val,
    'Lag_2': lag_2_val
}

st.markdown("<br>", unsafe_allow_html=True)
hitung = st.button('Hitung Prediksi Beban Listrik Sekarang ⚡', type='primary', use_container_width=True)

if hitung:
    if not model_loaded:
        st.error(f"Gagal mengeksekusi prediksi. Detail Error: {error_msg}")
    else:
        try:
            if hasattr(scaler, 'feature_names_in_'):
                URUTAN_FITUR_MODEL = scaler.feature_names_in_
            else:
                URUTAN_FITUR_MODEL = FITUR_DEFAULT
            
            df_input = pd.DataFrame([{col: input_data_dict[col] for col in URUTAN_FITUR_MODEL}])
            df_input_scaled = scaler.transform(df_input)
            prediksi_daya = model.predict(df_input_scaled)[0]
            
            # Card Tampilan Hasil
            st.markdown(f"""
                <div class="result-card">
                    <div style="font-size: 13px; font-weight: 600; color: #93C5FD;">PROYEKSI BEBAN ENERGI LISTRIK (ZONE 1)</div>
                    <div class="result-value">{prediksi_daya:,.2f} kW</div>
                </div>
            """, unsafe_allow_html=True)
            
            # Menggunakan class CSS buatan sendiri untuk menyuntikkan space kosong
            st.markdown('<div class="custom-margin-expander"></div>', unsafe_allow_html=True)
            
            with st.expander("🔮 Lihat Konversi Nilai Backend AI (Hour_Sin & Hour_Cos)"):
                df_visual_backend = pd.DataFrame({
                    'Nama Kolom Sesuai Dataset': URUTAN_FITUR_MODEL,
                    'Nilai yang Dikirim ke Model': [f"{input_data_dict[col]}" for col in URUTAN_FITUR_MODEL]
                })
                st.dataframe(df_visual_backend, use_container_width=True, hide_index=True)
                
        except Exception as e:
            st.error(f'Terjadi kendala teknis pada core engine prediksi: {e}')