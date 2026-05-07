import pandas as pd
import numpy as np
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import statsmodels.api as sm

from config import DATA_PROCESSED, OUTPUTS

os.makedirs(OUTPUTS, exist_ok=True)

# =========================
# CARREGAR DADOS
# =========================

print("📥 Carregando dataset...")

path = os.path.join(DATA_PROCESSED, "dataset_baseline.csv")
df = pd.read_csv(path)

# =========================
# DEFINIR FEATURES
# =========================

features = [
    "close",
    "volume",
    "RSI",
    "MA7",
    "MA25",
    "MA99"
]

target = "target"

# =========================
# LIMPEZA
# =========================

df = df.dropna()

X = df[features]
y = df[target]

# =========================
# NORMALIZAÇÃO
# =========================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# 1. P-VALUE (Logistic Regression)
# =========================

print("\n🔬 Calculando p-values...")

X_sm = sm.add_constant(X_scaled)

model = sm.Logit(y, X_sm)
result = model.fit(disp=False)

p_values = pd.DataFrame({
    "feature": ["const"] + features,
    "p_value": result.pvalues
})

p_values = p_values.sort_values("p_value")

print("\n📊 P-values:")
print(p_values)

# =========================
# 2. RANDOM FOREST IMPORTANCE
# =========================

print("\n🌲 Calculando importância (Random Forest)...")

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_scaled, y)

importance = pd.DataFrame({
    "feature": features,
    "importance": rf.feature_importances_
})

importance = importance.sort_values("importance", ascending=False)

print("\n📊 Feature Importance:")
print(importance)

# =========================
# SALVAR RESULTADOS
# =========================

p_values.to_csv(os.path.join(OUTPUTS, "p_values.csv"), index=False)
importance.to_csv(os.path.join(OUTPUTS, "feature_importance.csv"), index=False)

print("\n💾 Resultados salvos!")

# =========================
# COMBINAR RESULTADOS
# =========================

print("\n📌 COMBINANDO RESULTADOS...")

combined = importance.merge(p_values, on="feature")

# regra simples:
# alta importância + p-value baixo

# score exploratório
combined["score"] = combined["importance"] / combined["p_value"]

combined = combined.sort_values("score", ascending=False)

print("\n🏆 Ranking final das variáveis:")
print(combined)

combined.to_csv(os.path.join(OUTPUTS, "feature_ranking.csv"), index=False)

print("\n✅ Feature selection concluída!")