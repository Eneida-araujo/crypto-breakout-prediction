import pandas as pd
import numpy as np
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED, OUTPUTS

os.makedirs(OUTPUTS, exist_ok=True)

# =========================
# CARREGAR DADOS
# =========================

print("📥 Carregando dataset...")

path = os.path.join(DATA_PROCESSED, "BTCUSDT_dataset.csv")
df = pd.read_csv(path)

df = df.dropna()

# =========================
# FEATURES (SEM RSI)
# =========================

features = [
    "MA99",
    "MA25",
    "close"
]

target = "target"

X = df[features]
y = df[target]

# =========================
# NORMALIZAÇÃO (opcional para RF, mas mantém padrão)
# =========================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# TREINAR RANDOM FOREST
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
# CRIAR VARIÁVEL LATENTE
# =========================

print("🧠 Criando variável latente RF...")

latent_rf = rf.predict_proba(X_scaled)[:, 1]

df["latent_rf"] = latent_rf

# =========================
# IMPORTÂNCIA DAS FEATURES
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

output_path = os.path.join(DATA_PROCESSED, "dataset_with_latent_rf.csv")
df.to_csv(output_path, index=False)

importance.to_csv(os.path.join(OUTPUTS, "rf_importance_latent.csv"), index=False)

print(f"\n💾 Dataset salvo em: {output_path}")
print("💾 Importância salva em outputs/rf_importance_latent.csv")

print("\n✅ Variável latente RF criada com sucesso!")