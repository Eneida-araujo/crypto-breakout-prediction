import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED

print("📥 Carregando dataset...")

path = os.path.join(DATA_PROCESSED, "dataset_baseline.csv")
df = pd.read_csv(path)

df = df.dropna()

# =========================
# FEATURES OFICIAIS DO EXPERIMENTO
# =========================

selected = [
    "MA25",
    "MA99",
    "close",
    "RSI"
]

print("\n✅ Variáveis oficiais do P-value:")
print(selected)

# =========================
# SELEÇÃO
# =========================

print("\n✅ Variáveis selecionadas:")
print(selected)

# =========================
# NORMALIZAÇÃO
# =========================

scaler = StandardScaler()
X_selected = scaler.fit_transform(df[selected])

# =========================
# LATENTE (média simples)
# =========================

print("\n🧠 Criando variável latente (p-value)...")

latent = np.mean(X_selected, axis=1)

df_latent = pd.DataFrame()

df_latent["latent_pvalue"] = latent

df_latent["target"] = df["target"]

# =========================
# SALVAR
# =========================

output_path = os.path.join(DATA_PROCESSED, "dataset_latent_pvalue.csv")
df_latent.to_csv(output_path, index=False)

print("\n💾 Dataset salvo!")
print("✅ Latente p-value criada!")