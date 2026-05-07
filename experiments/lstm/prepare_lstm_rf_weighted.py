import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED

def create_sequences(df, feature, target, window=30):

    X, y = [], []

    for i in range(len(df) - window):
        X.append(df[[feature]].iloc[i:i+window].values)
        y.append(df[target].iloc[i+window])

    return np.array(X), np.array(y)


def prepare():

    path = os.path.join(DATA_PROCESSED, "dataset_latent_rf_weighted.csv")
    df = pd.read_csv(path)

    df = df.dropna()

    feature = "latent_rf_weighted"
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

    np.save(os.path.join(DATA_PROCESSED, "X_train_weighted.npy"), X_train)
    np.save(os.path.join(DATA_PROCESSED, "X_test_weighted.npy"), X_test)
    np.save(os.path.join(DATA_PROCESSED, "y_train_weighted.npy"), y_train)
    np.save(os.path.join(DATA_PROCESSED, "y_test_weighted.npy"), y_test)

    print("✅ Dados ponderados prontos!")


if __name__ == "__main__":
    prepare()