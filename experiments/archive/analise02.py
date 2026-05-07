import pandas as pd
from scipy.stats import ttest_ind
import os

# =========================================
# 1. CAMINHOS
# =========================================

base_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

input_file = os.path.join(base_path, "dataset_pre_eventos.csv")
output_file = os.path.join(base_path, "analise_estatistica.csv")

# =========================================
# 2. CARREGAR DADOS
# =========================================

df = pd.read_csv(input_file, sep=';', decimal=',')

df["variation"] = pd.to_numeric(df["variation"], errors='coerce')
df["volume"] = pd.to_numeric(df["volume"], errors='coerce')
df["RSI"] = pd.to_numeric(df["RSI"], errors='coerce')

df = df.dropna()

# =========================================
# 3. CORRELAÇÃO
# =========================================

corr = df[["variation", "volume", "RSI"]].corr()

# =========================================
# 4. SEPARAR FASES
# =========================================

fase_inicial = df[df["dia_relativo"].between(-30, -20)]
fase_final = df[df["dia_relativo"].between(-5, -1)]

# =========================================
# 5. MÉDIAS
# =========================================

medias = pd.DataFrame({
    "fase_inicial": fase_inicial[["variation", "volume", "RSI"]].mean(),
    "fase_final": fase_final[["variation", "volume", "RSI"]].mean()
})

# =========================================
# 6. TESTE T
# =========================================

resultados_t = []

for col in ["variation", "volume", "RSI"]:
    stat, p = ttest_ind(
        fase_inicial[col],
        fase_final[col],
        equal_var=False
    )

    resultados_t.append({
        "variavel": col,
        "p_value": p,
        "significativo": "SIM" if p < 0.05 else "NAO"
    })

teste_t_df = pd.DataFrame(resultados_t)

# =========================================
# 7. SALVAR EM UM ÚNICO ARQUIVO
# =========================================

with pd.ExcelWriter(output_file.replace(".csv", ".xlsx")) as writer:
    corr.to_excel(writer, sheet_name="correlacao")
    medias.to_excel(writer, sheet_name="medias")
    teste_t_df.to_excel(writer, sheet_name="teste_t")

# =========================================
# 8. PRINT FINAL
# =========================================

print("\nArquivos salvos com sucesso em:")
print(output_file.replace(".csv", ".xlsx"))