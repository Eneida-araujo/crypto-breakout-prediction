import pandas as pd
import numpy as np
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED, OUTPUTS

os.makedirs(OUTPUTS, exist_ok=True)

print("📥 Carregando dataset...")

path = os.path.join(DATA_PROCESSED, "dataset_baseline.csv")
df = pd.read_csv(path)

df = df.dropna()

# =========================
# TODAS AS FEATURES
# =========================

features = [
    "MA99",
    "MA25",
    "MA7",
    "close",
    "RSI",
    "volume"
]

target = "target"

X = df[features]
y = df[target]

# =========================
# NORMALIZAÇÃO
# =========================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# TREINAR RF
# =========================

print("🌲 Treinando Random Forest...")

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42,
    class_weight="balanced"
)

rf.fit(X_scaled, y)

# =========================
# IMPORTÂNCIAS
# =========================

importances = rf.feature_importances_

importance_df = pd.DataFrame({
    "feature": features,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\n📊 Importâncias:")
print(importance_df)

# =========================
# LATENTE PONDERADA
# =========================

print("\n🧠 Criando variável latente ponderada...")

weights = {
    "MA99": 0.22,
    "close": 0.19,
    "MA7": 0.17,
    "MA25": 0.16,
    "volume": 0.13,
    "RSI": 0.11
}

X_scaled_df = pd.DataFrame(
    X_scaled,
    columns=features
)

latent = (
    X_scaled_df["MA99"] * weights["MA99"] +
    X_scaled_df["close"] * weights["close"] +
    X_scaled_df["MA7"] * weights["MA7"] +
    X_scaled_df["MA25"] * weights["MA25"] +
    X_scaled_df["volume"] * weights["volume"] +
    X_scaled_df["RSI"] * weights["RSI"]
)

df["latent_rf_weighted"] = latent

# =========================
# SALVAR
# =========================

output_path = os.path.join(DATA_PROCESSED, "dataset_latent_rf_weighted.csv")
df_latent = pd.DataFrame()

df_latent["latent_rf_weighted"] = latent

df_latent["target"] = df["target"]

df_latent.to_csv(output_path, index=False)

importance_df.to_csv(os.path.join(OUTPUTS, "rf_weighted_importance.csv"), index=False)

print("\n💾 Dataset salvo!")
print("✅ Latente RF ponderada criada!")