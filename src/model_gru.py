import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense

def build_and_train_gru(X_train, y_train, seq_length, epochs=5, batch_size=64):
    # 1. Bangun Arsitektur GRU
    model = Sequential()
    model.add(GRU(50, return_sequences=False, input_shape=(seq_length, 1)))
    model.add(Dense(25))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mean_squared_error')

    # 2. Latih Model
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.1, verbose=0)
    
    return model

def predict_future(model, scaled_data, scaler, seq_length, future_hours):
    # Ambil data paling terakhir untuk memancing prediksi masa depan
    last_sequence = scaled_data[-seq_length:]
    current_sequence = last_sequence.reshape((1, seq_length, 1))
    
    future_predictions_scaled = []

    # Looping prediksi jam demi jam
    for _ in range(future_hours):
        next_price = model.predict(current_sequence, verbose=0)
        future_predictions_scaled.append(next_price[0, 0])
        
        # Geser urutan data: buang yang paling lama, masukkan prediksi baru
        next_price_reshaped = np.array([[[next_price[0, 0]]]])
        current_sequence = np.append(current_sequence[:, 1:, :], next_price_reshaped, axis=1)

    # Kembalikan skala ke harga asli
    future_predictions = scaler.inverse_transform(np.array(future_predictions_scaled).reshape(-1, 1))
    return future_predictions