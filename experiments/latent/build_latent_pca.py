import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# =========================================
# CARREGAR DATASET BASELINE
# =========================================

df = pd.read_csv("data/processed/dataset_baseline.csv")


# =========================================
# FEATURES
# =========================================

features = [
    "close",
    "MA7",
    "MA25",
    "MA99",
    "volume",
    "RSI"
]

X = df[features]


# =========================================
# NORMALIZAÇÃO
# =========================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# =========================================
# PCA → 1 COMPONENTE
# =========================================

pca = PCA(n_components=1)

latent = pca.fit_transform(X_scaled)


# =========================================
# DATASET FINAL
# =========================================

df_latent = pd.DataFrame()

df_latent["latent_pca"] = latent.flatten()

df_latent["target"] = df["target"]


# =========================================
# SALVAR
# =========================================

output_path = "data/processed/dataset_with_latent_pca.csv"

df_latent.to_csv(output_path, index=False)


# =========================================
# RESUMO
# =========================================

print("✅ Dataset PCA criado com sucesso!")

print("\n📊 Shape:")
print(df_latent.shape)

print("\n📊 Variância explicada:")
print(pca.explained_variance_ratio_)

print(f"\n📁 Salvo em: {output_path}")