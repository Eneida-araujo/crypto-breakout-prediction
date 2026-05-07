import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# =========================================
# 1. CAMINHO
# =========================================

base_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

output_excel = os.path.join(base_path, "validacao_lstm.xlsx")
output_plot = os.path.join(base_path, "grafico_lstm.png")

# =========================================
# 2. CARREGAR DADOS
# =========================================

X = np.load(os.path.join(base_path, "X_lstm.npy"))
y = np.load(os.path.join(base_path, "y_lstm.npy"))

# =========================================
# 3. SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================================
# 4. MODELO
# =========================================

model = Sequential([
    LSTM(50, input_shape=(X.shape[1], X.shape[2])),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse")

# =========================================
# 5. TREINO
# =========================================

history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=8,
    verbose=1
)

# =========================================
# 6. PREVISÃO
# =========================================

y_pred = model.predict(X_test).flatten()

# =========================================
# 7. MÉTRICAS
# =========================================

rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nRESULTADOS LSTM:\n")
print(f"RMSE: {rmse:.4f}")
print(f"R²: {r2:.4f}")

# =========================================
# 8. SALVAR RESULTADOS
# =========================================

df_result = pd.DataFrame({
    "real": y_test,
    "previsto": y_pred
})

df_metrics = pd.DataFrame({
    "RMSE": [rmse],
    "R2": [r2]
})

with pd.ExcelWriter(output_excel) as writer:
    df_result.to_excel(writer, sheet_name="predicoes", index=False)
    df_metrics.to_excel(writer, sheet_name="metricas", index=False)

# =========================================
# 9. GRÁFICO REAL VS PREVISTO
# =========================================

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Valor real")
plt.ylabel("Valor previsto")
plt.title("LSTM: Real vs Previsto")
plt.grid()

plt.savefig(output_plot)
plt.show()

print("\nArquivos salvos:")
print(output_excel)
print(output_plot)
