import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED

def create_sequences(df, feature, target, window_size=30):

    X, y = [], []

    for i in range(len(df) - window_size):
        X.append(df[[feature]].iloc[i:i+window_size].values)
        y.append(df[target].iloc[i+window_size])

    return np.array(X), np.array(y)


def prepare():

    print("📥 Carregando dataset RF + RSI...")

    path = os.path.join(DATA_PROCESSED, "dataset_with_latent_rf_rsi.csv")
    df = pd.read_csv(path)

    df = df.dropna()

    feature = "latent_rf_rsi"
    target = "target"

    # normalizar
    scaler = StandardScaler()

    df[[feature]] = scaler.fit_transform(df[[feature]])

    X, y = create_sequences(df, feature, target)

    split = int(len(X) * 0.8)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print("\n📊 Shapes:")

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    np.save(os.path.join(DATA_PROCESSED, "X_train_rf_rsi.npy"), X_train)
    np.save(os.path.join(DATA_PROCESSED, "X_test_rf_rsi.npy"), X_test)
    np.save(os.path.join(DATA_PROCESSED, "y_train_rf_rsi.npy"), y_train)
    np.save(os.path.join(DATA_PROCESSED, "y_test_rf_rsi.npy"), y_test)

    print("✅ Dados RF + RSI prontos!")


if __name__ == "__main__":
    prepare()