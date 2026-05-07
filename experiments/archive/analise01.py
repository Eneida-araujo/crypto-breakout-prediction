import pandas as pd
import matplotlib.pyplot as plt

# =========================================
# 1. CARREGAR DADOS
# =========================================

file_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes\dataset_pre_eventos.csv"

dataset_df = pd.read_csv(file_path, sep=';', decimal=',')

print("\nColunas disponíveis no dataset:")
print(dataset_df.columns)

# =========================================
# 2. GARANTIR TIPOS NUMÉRICOS
# =========================================

dataset_df["variation"] = pd.to_numeric(dataset_df["variation"], errors='coerce')
dataset_df["volume"] = pd.to_numeric(dataset_df["volume"], errors='coerce')

# RSI pode não existir ainda → tratar com segurança
if "RSI" in dataset_df.columns:
    dataset_df["RSI"] = pd.to_numeric(dataset_df["RSI"], errors='coerce')

# =========================================
# 3. AGRUPAR PADRÃO MÉDIO
# =========================================

padrao = dataset_df.groupby("dia_relativo").agg({
    "variation": "mean",
    "volume": "mean",
    "RSI": "mean"
}).reset_index()

padrao = padrao.sort_values("dia_relativo")

# =========================================
# 4. NORMALIZAÇÃO (IMPORTANTE)
# =========================================

def normalize(series):
    return (series - series.min()) / (series.max() - series.min())

padrao["volume_norm"] = normalize(padrao["volume"])
padrao["RSI_norm"] = normalize(padrao["RSI"])

# =========================================
# 5. GRÁFICO MULTIVARIÁVEL
# =========================================

import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))

# variação (já está proporcional)
plt.plot(padrao["dia_relativo"], padrao["variation"], label="Variação média")

# RSI normalizado
plt.plot(padrao["dia_relativo"], padrao["RSI_norm"], label="RSI (normalizado)")

# volume normalizado
plt.plot(padrao["dia_relativo"], padrao["volume_norm"], label="Volume (normalizado)")

plt.xlabel("Dias antes do evento")
plt.ylabel("Escala normalizada")
plt.title("Padrão multivariável antes dos rompimentos")

plt.legend()
plt.grid()

plt.show()

# =========================================
# 4. GERAR GRÁFICO
# =========================================

plt.figure(figsize=(10,5))

# variação (principal)
plt.plot(padrao["dia_relativo"], padrao["variation"], label="Variação média")

# RSI (somente se existir)
if "RSI" in padrao.columns:
    plt.plot(padrao["dia_relativo"], padrao["RSI"], label="RSI médio")

plt.xlabel("Dias antes do evento")
plt.ylabel("Valor médio")
plt.title("Padrão médio antes dos rompimentos")

plt.legend()
plt.grid()

plt.show()

# =========================================
# 5. SALVAR RESULTADO (OPCIONAL)
# =========================================

output_path = file_path.replace("dataset_pre_eventos.csv", "padrao_medio.csv")
padrao.to_csv(output_path, index=False, sep=';', decimal=',')

print("\nArquivo de padrão médio salvo em:")
print(output_path)