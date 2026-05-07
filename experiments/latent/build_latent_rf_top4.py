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
# TOP 4 RF
# =========================

features = [
    "MA99",
    "MA25",
    "MA7",
    "close"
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
# RF
# =========================

print("🌲 Treinando RF (Top 4)...")

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42,
    class_weight="balanced"
)

rf.fit(X_scaled, y)

# =========================
# LATENTE
# =========================

latent = rf.predict_proba(X_scaled)[:, 1]
df["latent_rf_top4"] = latent

# =========================
# IMPORTÂNCIA
# =========================

importance = pd.DataFrame({
    "feature": features,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

print("\n📊 Importância:")
print(importance)

# =========================
# SALVAR
# =========================

df_latent = pd.DataFrame()

df_latent["latent_rf_top4"] = latent

df_latent["target"] = df["target"]

output_path = os.path.join(
    DATA_PROCESSED,
    "dataset_latent_rf_top4.csv"
)

df_latent.to_csv(output_path, index=False)

importance.to_csv(
    os.path.join(OUTPUTS, "rf_top4_importance.csv"),
    index=False
)

print("\n💾 Dataset salvo!")
print("✅ Latente RF Top4 criada!")