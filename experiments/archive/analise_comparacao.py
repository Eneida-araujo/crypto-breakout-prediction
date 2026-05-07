import pandas as pd
import matplotlib.pyplot as plt
import os

# =========================================
# 1. CAMINHOS
# =========================================

base_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

file_teorico = os.path.join(base_path, "dataset_com_latente.csv")
file_rf = os.path.join(base_path, "dataset_com_latente_rf.csv")

# =========================================
# 2. CARREGAR
# =========================================

df1 = pd.read_csv(file_teorico, sep=';', decimal=',')
df2 = pd.read_csv(file_rf, sep=';', decimal=',')

# juntar
df = df1.merge(df2[["data_evento", "dia_relativo", "latent_rf"]],
               on=["data_evento", "dia_relativo"])

# =========================================
# 3. PADRÃO MÉDIO
# =========================================

padrao = df.groupby("dia_relativo")[["latent", "latent_rf"]].mean().reset_index()

padrao = padrao.sort_values("dia_relativo")

# =========================================
# 4. GRÁFICO
# =========================================

plt.figure(figsize=(10,5))

plt.plot(padrao["dia_relativo"], padrao["latent"], label="Latente Teórica")
plt.plot(padrao["dia_relativo"], padrao["latent_rf"], label="Latente RF")

plt.xlabel("Dias antes do evento")
plt.ylabel("Valor médio")
plt.title("Comparação das variáveis latentes")

plt.legend()
plt.grid()

plt.show()
