import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED

def create_sequences(df, features, target, window_size=30):

    X = []
    y = []

    for i in range(len(df) - window_size):

        X.append(df[features].iloc[i:i+window_size].values)
        y.append(df[target].iloc[i+window_size])

    return np.array(X), np.array(y)


def prepare_lstm_data():

    print("📥 Carregando dataset...")

    path = os.path.join(DATA_PROCESSED, "dataset_baseline.csv")
    df = pd.read_csv(path)

    # =========================
    # FEATURES SELECIONADAS
    # =========================

    features = [
        "close",
        "volume",
        "RSI",
        "MA7",
        "MA25",
        "MA99"
    ]

    target = "target"

    # =========================
    # NORMALIZAÇÃO
    # =========================

    print("⚙️ Normalizando dados...")

    scaler = StandardScaler()

    df[features] = scaler.fit_transform(df[features])

    # =========================
    # CRIAR SEQUÊNCIAS
    # =========================

    print("🔗 Criando sequências...")

    X, y = create_sequences(df, features, target)

    # =========================
    # SPLIT TEMPORAL (CRÍTICO)
    # =========================

    split = int(len(X) * 0.8)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print("\n📊 Shapes:")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    # =========================
    # SALVAR
    # =========================

    np.save(os.path.join(DATA_PROCESSED, "X_train_baseline.npy"), X_train)
    np.save(os.path.join(DATA_PROCESSED, "X_test_baseline.npy"), X_test)
    np.save(os.path.join(DATA_PROCESSED, "y_train_baseline.npy"), y_train)
    np.save(os.path.join(DATA_PROCESSED, "y_test_baseline.npy"), y_test)

    print("\n✅ Dados preparados para LSTM!")


if __name__ == "__main__":
    prepare_lstm_data()