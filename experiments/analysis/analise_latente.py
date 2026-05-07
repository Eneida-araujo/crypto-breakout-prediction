import pandas as pd
import matplotlib.pyplot as plt
import os

# =========================================
# 1. CARREGAR DADOS
# =========================================

base_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

file_path = os.path.join(base_path, "dataset_com_latente.csv")

df = pd.read_csv(file_path, sep=';', decimal=',')

df["latent"] = pd.to_numeric(df["latent"], errors='coerce')

df = df.dropna()

# =========================================
# 2. PADRÃO MÉDIO
# =========================================

padrao = df.groupby("dia_relativo")["latent"].mean().reset_index()

padrao = padrao.sort_values("dia_relativo")

# =========================================
# 3. GRÁFICO
# =========================================

plt.figure(figsize=(10,5))

plt.plot(padrao["dia_relativo"], padrao["latent"], label="Variável Latente")

plt.xlabel("Dias antes do evento")
plt.ylabel("Valor médio")
plt.title("Comportamento da variável latente antes do rompimento")

plt.legend()
plt.grid()

plt.show()
