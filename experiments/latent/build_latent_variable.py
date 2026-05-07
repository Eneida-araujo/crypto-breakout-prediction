import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED

# =========================
# CARREGAR DATASET
# =========================

print("📥 Carregando dataset baseline...")

path = os.path.join(DATA_PROCESSED, "dataset_baseline.csv")

df = pd.read_csv(path)

df = df.dropna()

# =========================
# FEATURES OFICIAIS
# =========================

features = [
    "MA99",
    "MA25",
    "close"
]

# =========================
# NORMALIZAÇÃO
# =========================

print("⚙️ Normalizando variáveis...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(df[features])

X_scaled = pd.DataFrame(
    X_scaled,
    columns=features
)

# =========================
# PESOS MANUAIS
# =========================

weights = {
    "MA99": 0.35,
    "MA25": 0.33,
    "close": 0.31
}

# =========================
# LATENTE PONDERADA
# =========================

print("🧠 Criando variável latente ponderada...")

latent = (
    X_scaled["MA99"] * weights["MA99"] +
    X_scaled["MA25"] * weights["MA25"] +
    X_scaled["close"] * weights["close"]
)

# =========================
# DATASET FINAL
# =========================

df_latent = pd.DataFrame()

df_latent["latent_variable"] = latent

df_latent["target"] = df["target"]

# =========================
# SALVAR
# =========================

output_path = os.path.join(
    DATA_PROCESSED,
    "dataset_com_latente.csv"
)

df_latent.to_csv(output_path, index=False)

# =========================
# RESUMO
# =========================

print("\n✅ Variável latente criada com sucesso!")

print("\n📊 Shape:")
print(df_latent.shape)

print(f"\n📁 Salvo em: {output_path}")