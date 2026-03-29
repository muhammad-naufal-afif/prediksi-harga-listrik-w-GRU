import streamlit as st
import pandas as pd
import numpy as np  # <--- Tambahkan baris ini
import plotly.graph_objects as go
from src.data_processor import load_and_preprocess_data, prepare_training_data
from src.model_gru import build_and_train_gru, predict_future

# Konfigurasi Halaman Streamlit
st.set_page_config(page_title="Prediksi Harga Listrik GRU", layout="wide")
st.title("⚡ Prediksi Harga Listrik (Regional Reference Price) dengan Algoritma GRU")
st.write("Aplikasi ini memproses data historis harga listrik Queensland (QLD1) dan memprediksi harga di masa depan.")

# Sidebar untuk Pengaturan Parameter
st.sidebar.header("⚙️ Pengaturan Parameter Model")
seq_length = st.sidebar.slider("Sequence Length (Jam ke belakang)", min_value=12, max_value=72, value=24)
epochs = st.sidebar.slider("Jumlah Epochs (Latihan)", min_value=1, max_value=50, value=5)
future_hours = st.sidebar.slider("Jam ke Depan (Prediksi)", min_value=1, max_value=48, value=24)

filepath = "data/PRICE_AND_DEMAND_2024_2025_FULL_COMBINED.csv"

# Tombol untuk menjalankan proses
if st.button("🚀 Jalankan Pelatihan & Prediksi"):
    with st.spinner('1. Memuat dan membersihkan data...'):
        df_hourly = load_and_preprocess_data(filepath)
        X, y, scaler, scaled_data = prepare_training_data(df_hourly, seq_length)
        
        # Memisahkan data training dan testing (80:20)
        split_idx = int(len(X) * 0.8)
        X_train, y_train = X[:split_idx], y[:split_idx]

    with st.spinner(f'2. Melatih model GRU ({epochs} Epochs)... (Mohon tunggu)'):
        model = build_and_train_gru(X_train, y_train, seq_length, epochs)

    with st.spinner(f'3. Memprediksi harga untuk {future_hours} jam ke depan...'):
        future_preds = predict_future(model, scaled_data, scaler, seq_length, future_hours)
        
        # Menyiapkan waktu (index) untuk grafik prediksi
        last_date = df_hourly.index[-1]
        future_dates = [last_date + pd.Timedelta(hours=i) for i in range(1, future_hours + 1)]

    st.success("✅ Proses selesai!")

    # Membagi layout menjadi 2 kolom
    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader("📈 Grafik Prediksi Masa Depan")
        # Menggunakan Plotly untuk grafik interaktif
        fig = go.Figure()
        # Data historis (tampilkan 72 jam terakhir saja agar tidak terlalu padat)
        fig.add_trace(go.Scatter(x=df_hourly.index[-72:], y=df_hourly['RRP'][-72:], mode='lines', name='Harga Aktual (72 Jam Terakhir)', line=dict(color='blue')))
        # Data Prediksi
        fig.add_trace(go.Scatter(x=future_dates, y=future_preds.flatten(), mode='lines+markers', name='Prediksi GRU', line=dict(color='orange', dash='dot')))
        
        fig.update_layout(xaxis_title="Waktu", yaxis_title="Harga (AUD/MWh)", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📋 Tabel Hasil Prediksi")
        # Tampilkan hasil prediksi dalam bentuk tabel yang rapi
        df_results = pd.DataFrame({
            'Waktu': future_dates,
            'Prediksi RRP': np.round(future_preds.flatten(), 2)
        })
        st.dataframe(df_results, hide_index=True)