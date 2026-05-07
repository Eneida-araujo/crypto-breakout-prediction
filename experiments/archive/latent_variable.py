import pandas as pd
import os

# =========================================
# 1. CARREGAR DADOS
# =========================================

base_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

input_file = os.path.join(base_path, "dataset_pre_eventos.csv")
output_file = os.path.join(base_path, "dataset_com_latente.csv")

df = pd.read_csv(input_file, sep=';', decimal=',')

# garantir tipos
df["variation"] = pd.to_numeric(df["variation"], errors='coerce')
df["volume"] = pd.to_numeric(df["volume"], errors='coerce')
df["RSI"] = pd.to_numeric(df["RSI"], errors='coerce')

df = df.dropna()

# =========================================
# 2. NORMALIZAÇÃO
# =========================================

def normalize(series):
    return (series - series.min()) / (series.max() - series.min())

df["variation_norm"] = normalize(df["variation"])
df["volume_norm"] = normalize(df["volume"])
df["RSI_norm"] = normalize(df["RSI"])

# =========================================
# 3. VARIÁVEL LATENTE
# =========================================

df["latent"] = (
    0.4 * (1 - df["RSI_norm"]) +
    0.4 * (1 - df["variation_norm"]) +
    0.2 * df["volume_norm"]
)

# =========================================
# 4. SALVAR RESULTADO
# =========================================

df.to_csv(output_file, index=False, sep=';', decimal=',')

print("\nArquivo com variável latente salvo em:")
print(output_file)