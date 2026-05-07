import pandas as pd
import numpy as np
import os

from config import DATA_PROCESSED

def create_sequences(df, feature, target, window_size=30):

    X, y = [], []

    for i in range(len(df) - window_size):
        X.append(df[[feature]].iloc[i:i+window_size].values)
        y.append(df[target].iloc[i+window_size])

    return np.array(X), np.array(y)


def prepare_rf_data():

    print("📥 Carregando dataset RF...")

    path = os.path.join(DATA_PROCESSED, "dataset_with_latent_rf.csv")
    df = pd.read_csv(path)

    df = df.dropna()

    feature = "latent_rf"
    target = "target"

    # normalizar
    df[feature] = (df[feature] - df[feature].mean()) / df[feature].std()

    X, y = create_sequences(df, feature, target)

    split = int(len(X) * 0.8)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    np.save(os.path.join(DATA_PROCESSED, "X_train_rf.npy"), X_train)
    np.save(os.path.join(DATA_PROCESSED, "X_test_rf.npy"), X_test)
    np.save(os.path.join(DATA_PROCESSED, "y_train_rf.npy"), y_train)
    np.save(os.path.join(DATA_PROCESSED, "y_test_rf.npy"), y_test)

    print("✅ Dados RF prontos!")


if __name__ == "__main__":
    prepare_rf_data()