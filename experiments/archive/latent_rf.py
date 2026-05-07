import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# =========================================
# 1. CAMINHOS
# =========================================

base_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

input_file = os.path.join(base_path, "dataset_pre_eventos.csv")
output_file = os.path.join(base_path, "dataset_com_latente_rf.csv")

# =========================================
# 2. CARREGAR DADOS
# =========================================

df = pd.read_csv(input_file, sep=';', decimal=',')

# converter tipos
df["variation"] = pd.to_numeric(df["variation"], errors='coerce')
df["volume"] = pd.to_numeric(df["volume"], errors='coerce')
df["RSI"] = pd.to_numeric(df["RSI"], errors='coerce')

df = df.dropna()

# =========================================
# 3. TARGET
# =========================================

df["target"] = df["dia_relativo"].apply(lambda x: 1 if -5 <= x <= -1 else 0)

# =========================================
# 4. FEATURES
# =========================================

X = df[["variation", "volume", "RSI"]]
y = df["target"]

# =========================================
# 5. TREINO
# =========================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X, y)

# =========================================
# 6. GERAR LATENTE RF
# =========================================

df["latent_rf"] = model.predict_proba(X)[:, 1]

# =========================================
# 7. SALVAR
# =========================================

df.to_csv(output_file, index=False, sep=';', decimal=',')

print("\nArquivo com variável latente RF salvo em:")
print(output_file)
