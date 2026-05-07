import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler
from config import DATA_PROCESSED

def create_sequences(data, target, window=30):
    X, y = [], []

    for i in range(len(data) - window):
        X.append(data[i:i+window])
        y.append(target[i+window])

    return np.array(X), np.array(y)


def prepare():

    print("📥 Carregando dataset...")

    path = os.path.join(DATA_PROCESSED, "BTCUSDT_dataset.csv")
    df = pd.read_csv(path)

    df = df.dropna()

    features = ["MA99", "MA25", "MA7", "close", "RSI"]
    target = "target"

    # =========================
    # NORMALIZAÇÃO
    # =========================

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])

    # =========================
    # SEQUÊNCIAS
    # =========================

    X, y = create_sequences(X_scaled, df[target].values)

    # =========================
    # SPLIT TEMPORAL
    # =========================

    split = int(len(X) * 0.8)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # =========================
    # SALVAR
    # =========================

    np.save(os.path.join(DATA_PROCESSED, "X_train_top5.npy"), X_train)
    np.save(os.path.join(DATA_PROCESSED, "X_test_top5.npy"), X_test)
    np.save(os.path.join(DATA_PROCESSED, "y_train_top5.npy"), y_train)
    np.save(os.path.join(DATA_PROCESSED, "y_test_top5.npy"), y_test)

    print("\n📊 Shapes:")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    print("\n✅ Dados TOP5 prontos!")


if __name__ == "__main__":
    prepare()