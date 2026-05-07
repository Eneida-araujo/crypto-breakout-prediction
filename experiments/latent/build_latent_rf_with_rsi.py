import pandas as pd
import numpy as np
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED, OUTPUTS

os.makedirs(OUTPUTS, exist_ok=True)

print("📥 Carregando dataset baseline...")

path = os.path.join(DATA_PROCESSED, "dataset_baseline.csv")
df = pd.read_csv(path)

df = df.dropna()

# =========================
# FEATURES COM RSI
# =========================

features = [
    "MA99",
    "MA25",
    "close",
    "RSI"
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
# RANDOM FOREST
# =========================

print("🌲 Treinando RF com RSI...")

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42,
    class_weight="balanced"
)

rf.fit(X_scaled, y)

# =========================
# VARIÁVEL LATENTE
# =========================

latent_rf = rf.predict_proba(X_scaled)[:, 1]
df["latent_rf_rsi"] = latent_rf

# =========================
# IMPORTÂNCIA
# =========================

importance = pd.DataFrame({
    "feature": features,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

print("\n📊 Importância das variáveis:")
print(importance)

# =========================
# SALVAR
# =========================

output_path = os.path.join(DATA_PROCESSED, "dataset_with_latent_rf_rsi.csv")
df_latent = pd.DataFrame()

df_latent["latent_rf_rsi"] = latent_rf

df_latent["target"] = df["target"]

df_latent.to_csv(output_path, index=False)

importance.to_csv(os.path.join(OUTPUTS, "rf_importance_with_rsi.csv"), index=False)

print(f"\n💾 Dataset salvo em: {output_path}")
print("💾 Importância salva em outputs/rf_importance_with_rsi.csv")

print("\n✅ Latente RF com RSI criada!")
