import pandas as pd
import os

# =========================================
# CARREGAR DATASET BASE
# =========================================

df = pd.read_csv("data/processed/BTCUSDT_dataset.csv")

# =========================================
# VARIÁVEIS DO BASELINE
# =========================================

baseline_cols = [
    "close",
    "MA7",
    "MA25",
    "MA99",
    "volume",
    "RSI",
    "target"
]

df_baseline = df[baseline_cols].copy()

# =========================================
# REMOVER NaN
# =========================================

df_baseline = df_baseline.dropna().reset_index(drop=True)

# =========================================
# SALVAR
# =========================================

output_path = "data/processed/dataset_baseline.csv"

df_baseline.to_csv(output_path, index=False)

# =========================================
# RESUMO
# =========================================

print("✅ Dataset BASELINE criado com sucesso!")

print("\n📊 Shape:")
print(df_baseline.shape)

print("\n📊 Targets:")
print(df_baseline["target"].value_counts())

print(f"\n📁 Salvo em: {output_path}")