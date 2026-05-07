import numpy as np
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.model_selection import train_test_split

# caminho
base_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

X = np.load(os.path.join(base_path, "X_lstm.npy"))
y = np.load(os.path.join(base_path, "y_lstm.npy"))

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================================
# MODELO
# =========================================

model = Sequential([
    LSTM(50, input_shape=(X.shape[1], X.shape[2])),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse"
)

# treino
model.fit(X_train, y_train, epochs=20, batch_size=8)

# avaliação
loss = model.evaluate(X_test, y_test)

print("\nLoss (MSE):", loss)