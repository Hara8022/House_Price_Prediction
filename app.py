
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 1. Judul Aplikasi
st.title("Aplikasi Prediksi Harga Rumah")
st.write("Masukkan detail properti di bawah ini untuk mendapatkan estimasi harga.")

# 2. Fungsi untuk memuat Model dan Scaler
@st.cache_resource
def load_assets():
    with open('theil_sen_regressor_model.pkl', 'rb') as m_file:
        model = pickle.load(m_file)
    with open('standard_scaler.pkl', 'rb') as s_file:
        scaler = pickle.load(s_file)
    return model, scaler

try:
    model, scaler = load_assets()
except FileNotFoundError:
    st.error("File model atau scaler tidak ditemukan. Pastikan 'theil_sen_regressor_model.pkl' dan 'standard_scaler.pkl' ada di direktori yang sama.")
    st.stop()

# 3. Form Input Pengguna
with st.sidebar:
    st.header("Parameter Input")
    
    # Numerik inputs
    sq_footage = st.number_input("Square Footage", min_value=500, max_value=10000, value=2800)
    lot_size = st.number_input("Lot Size", min_value=0.1, max_value=10.0, value=2.5)
    year_built = st.number_input("Year Built", min_value=1800, max_value=2025, value=1990)
    
    # Kategorikal/Diskrit inputs menggunakan selectbox (Combo Box)
    bedrooms = st.selectbox("Number of Bedrooms", options=[1, 2, 3, 4, 5], index=2)
    bathrooms = st.selectbox("Number of Bathrooms", options=[1, 2, 3], index=1)
    garage_size = st.selectbox("Garage Size", options=[0, 1, 2], index=1)
    neighborhood = st.selectbox("Neighborhood Quality (1-10)", options=list(range(1, 11)), index=4)

# 4. Tombol Prediksi
if st.button("Prediksi Harga"):
    # Menyiapkan data input dalam format dictionary
    # Penting: Urutan kolom harus sesuai dengan saat training
    input_data = {
        'Square_Footage': sq_footage,
        'Num_Bedrooms': bedrooms,
        'Num_Bathrooms': bathrooms,
        'Year_Built': year_built,
        'Lot_Size': lot_size,
        'Garage_Size': garage_size,
        'Neighborhood_Quality': neighborhood
    }
    
    df_input = pd.DataFrame([input_data])
    
    # Pastikan urutan fitur alfabetis sesuai dengan proses scaling sebelumnya
    features_order = sorted(['Square_Footage', 'Num_Bedrooms', 'Num_Bathrooms', 'Year_Built', 'Lot_Size', 'Garage_Size', 'Neighborhood_Quality'])
    df_input = df_input[features_order]
    
    # Preprocessing (Scaling)
    df_input_scaled = scaler.transform(df_input)
    
    # Prediksi
    prediction = model.predict(df_input_scaled)
    
    # Menampilkan Hasil
    st.success(f"### Hasil Prediksi Harga Rumah: ${prediction[0]:,.2f}")
    
    # Detail Ringkasan
    st.info(f"Estimasi berdasarkan luas {sq_footage} sqft di lingkungan kualitas {neighborhood}.")
