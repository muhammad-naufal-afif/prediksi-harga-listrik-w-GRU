import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess_data(filepath):
    # 1. Load Data
    df = pd.read_csv(filepath)
    df['SETTLEMENTDATE'] = pd.to_datetime(df['SETTLEMENTDATE'])
    df.set_index('SETTLEMENTDATE', inplace=True)

    # 2. Resample ke Hourly (per jam)
    df_hourly = df[['TOTALDEMAND', 'RRP']].resample('H').mean()
    df_hourly.dropna(inplace=True)

    return df_hourly

def prepare_training_data(df_hourly, seq_length=24):
    # Mengambil kolom RRP (Harga)
    data = df_hourly[['RRP']].values

    # Scaling Data (0 - 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    # Membuat Sequences
    X, y = [], []
    for i in range(len(scaled_data) - seq_length):
        X.append(scaled_data[i:i+seq_length])
        y.append(scaled_data[i+seq_length, 0])
        
    return np.array(X), np.array(y), scaler, scaled_data