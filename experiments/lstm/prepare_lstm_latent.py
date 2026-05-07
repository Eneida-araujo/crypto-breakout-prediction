import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED

def create_sequences(df, features, target, window_size=30):

    X, y = [], []

    for i in range(len(df) - window_size):
        X.append(df[features].iloc[i:i+window_size].values)
        y.append(df[target].iloc[i+window_size])

    return np.array(X), np.array(y)


def prepare_latent_data():

    print("📥 Carregando dataset com variável latente...")

    path = os.path.join(DATA_PROCESSED, "dataset_with_latent_pca.csv")
    df = pd.read_csv(path)

    df = df.dropna()

    # 🔥 NOVAS FEATURES
    features = ["latent_pca"]

    target = "target"

    # NORMALIZAÇÃO
    scaler = StandardScaler()

    df[features] = scaler.fit_transform(df[features])

    # SEQUÊNCIAS
    X, y = create_sequences(df, features, target)

    # SPLIT TEMPORAL
    split = int(len(X) * 0.8)

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print("\n📊 Shapes:")

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    # SALVAR
    np.save(os.path.join(DATA_PROCESSED, "X_train_latent.npy"), X_train)
    np.save(os.path.join(DATA_PROCESSED, "X_test_latent.npy"), X_test)
    np.save(os.path.join(DATA_PROCESSED, "y_train_latent.npy"), y_train)
    np.save(os.path.join(DATA_PROCESSED, "y_test_latent.npy"), y_test)

    print("✅ Dados latentes prontos!")


if __name__ == "__main__":
    prepare_latent_data()