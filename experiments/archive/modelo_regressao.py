import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# =========================================
# 1. CAMINHOS
# =========================================

base_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

input_file = os.path.join(base_path, "dataset_pre_eventos.csv")
output_file = os.path.join(base_path, "resultado_regressao.xlsx")

# =========================================
# 2. CARREGAR DADOS
# =========================================

df = pd.read_csv(input_file, sep=';', decimal=',')

# converter tipos
df["variation"] = pd.to_numeric(df["variation"], errors='coerce')
df["volume"] = pd.to_numeric(df["volume"], errors='coerce')
df["RSI"] = pd.to_numeric(df["RSI"], errors='coerce')

df = df.dropna()

# =========================================
# 3. TARGET CONTÍNUO
# =========================================

df["target"] = (df["dia_relativo"] + 30) / 29

# =========================================
# 4. FEATURES
# =========================================

X = df[["variation", "volume", "RSI"]]
y = df["target"]

# =========================================
# 5. SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================================
# 6. MODELO
# =========================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# =========================================
# 7. PREVISÃO
# =========================================

y_pred = model.predict(X_test)

# =========================================
# 8. MÉTRICAS
# =========================================

rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nRESULTADOS:\n")
print(f"RMSE: {rmse:.4f}")
print(f"R²: {r2:.4f}")

# =========================================
# 9. SALVAR RESULTADOS
# =========================================

result_df = pd.DataFrame({
    "real": y_test,
    "previsto": y_pred
})

metrics_df = pd.DataFrame({
    "RMSE": [rmse],
    "R2": [r2]
})

with pd.ExcelWriter(output_file) as writer:
    result_df.to_excel(writer, sheet_name="predicoes", index=False)
    metrics_df.to_excel(writer, sheet_name="metricas", index=False)

print("\nArquivo salvo em:")
print(output_file)
