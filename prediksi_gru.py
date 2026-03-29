import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout

print("1. Memuat Data...")
# Ganti nama file sesuai dengan file gabungan Anda
df = pd.read_csv("PRICE_AND_DEMAND_2024_2025_FULL_COMBINED.csv")
df['SETTLEMENTDATE'] = pd.to_datetime(df['SETTLEMENTDATE'])
df.set_index('SETTLEMENTDATE', inplace=True)

print("2. Resampling Data...")
# Rata-ratakan data per 5 menit menjadi per 1 jam agar model lebih stabil
df_hourly = df[['TOTALDEMAND', 'RRP']].resample('H').mean()
df_hourly.dropna(inplace=True)

print("3. Persiapan Data untuk GRU...")
# Kita hanya mengambil kolom harga (RRP) untuk prediksi univariate
data = df_hourly[['RRP']].values

# Scaling data ke rentang 0 hingga 1 (sangat penting untuk Neural Network)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Fungsi untuk membuat sequence (jendela waktu)
def create_sequences(dataset, seq_length):
    X, y = [], []
    for i in range(len(dataset) - seq_length):
        X.append(dataset[i:i+seq_length])
        y.append(dataset[i+seq_length, 0])
    return np.array(X), np.array(y)

# Gunakan 24 jam terakhir untuk memprediksi 1 jam ke depan
seq_length = 24  
X, y = create_sequences(scaled_data, seq_length)

# Membagi data menjadi Training (80%) dan Testing (20%)
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Bentuk Data Training: {X_train.shape}")
print(f"Bentuk Data Testing: {X_test.shape}")

print("4. Membangun Model GRU...")
model = Sequential()
# Layer GRU
model.add(GRU(50, return_sequences=False, input_shape=(seq_length, 1)))
# Layer Dense
model.add(Dense(25))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

print("5. Melatih Model...")
# Catatan: Saya menggunakan epochs=10 sebagai contoh. 
# Untuk hasil lebih akurat, naikkan epochs (misal 50 atau 100)
model.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.1, verbose=1)

print("6. Melakukan Prediksi...")
predictions = model.predict(X_test)

# Mengembalikan skala data prediksi dan aktual ke nilai aslinya (AUD/MWh)
predictions = scaler.inverse_transform(predictions)
actual = scaler.inverse_transform(y_test.reshape(-1, 1))

print("7. Visualisasi Hasil Prediksi...")
# Menampilkan 200 jam terakhir dari data testing agar grafik lebih mudah dibaca
plt.figure(figsize=(14, 6))
plt.plot(actual[-200:], color='blue', label='Harga Aktual (RRP)', linewidth=1.5)
plt.plot(predictions[-200:], color='red', label='Prediksi GRU', linestyle='--', linewidth=1.5)
plt.title('Prediksi Harga Listrik (RRP) Menggunakan GRU - 200 Jam Terakhir')
plt.xlabel('Waktu (Jam)')
plt.ylabel('Harga (AUD/MWh)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================================
# TAMBAHAN: MEMPREDIKSI HARGA DI MASA DEPAN (FUTURE FORECASTING)
# =========================================================================

print("\n8. Memprediksi Harga untuk 24 Jam ke Depan...")

future_hours = 24 # Jumlah jam ke depan yang ingin diprediksi
future_predictions_scaled = []

# Ambil 24 data (jam) paling terakhir dari SELURUH dataset kita
last_sequence = scaled_data[-seq_length:]
current_sequence = last_sequence.reshape((1, seq_length, 1))

# Looping untuk memprediksi jam demi jam
for i in range(future_hours):
    # Prediksi harga 1 jam berikutnya
    next_price = model.predict(current_sequence, verbose=0)
    future_predictions_scaled.append(next_price[0, 0])
    
    # Update urutan data: 
    # Buang harga jam paling tua (indeks 0), dan masukkan harga prediksi terbaru ke belakang
    next_price_reshaped = np.array([[[next_price[0, 0]]]])
    current_sequence = np.append(current_sequence[:, 1:, :], next_price_reshaped, axis=1)

# Kembalikan skala prediksi ke mata uang asli (AUD/MWh)
future_predictions = scaler.inverse_transform(np.array(future_predictions_scaled).reshape(-1, 1))

# Membuat rentang waktu untuk masa depan
last_date = df_hourly.index[-1]
future_dates = [last_date + pd.Timedelta(hours=i) for i in range(1, future_hours + 1)]

# Menampilkan hasil di terminal
print(f"\n--- Prediksi Harga untuk {future_hours} Jam ke Depan ---")
for date, price in zip(future_dates, future_predictions):
    print(f"{date.strftime('%Y-%m-%d %H:%00')}: {price[0]:.2f} AUD/MWh")

print("\n9. Visualisasi Prediksi Masa Depan...")
plt.figure(figsize=(10, 5))
plt.plot(future_dates, future_predictions, color='green', marker='o', linestyle='dashed', label='Prediksi Masa Depan')
plt.title(f'Prediksi Harga Listrik - {future_hours} Jam ke Depan')
plt.xlabel('Waktu')
plt.ylabel('Harga (AUD/MWh)')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()