import pandas as pd
import numpy as np
import os

# caminho
base_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

file_path = os.path.join(base_path, "dataset_pre_eventos.csv")

df = pd.read_csv(file_path, sep=';', decimal=',')

# converter
for col in ["variation", "volume", "RSI"]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna()

# target contínuo
df["target"] = (df["dia_relativo"] + 30) / 29

# =========================================
# CRIAR SEQUÊNCIAS
# =========================================

sequences = []
targets = []

for event in df["data_evento"].unique():
    temp = df[df["data_evento"] == event].sort_values("dia_relativo")
    
    if len(temp) >= 30:
        seq = temp[["variation", "volume", "RSI"]].values[-30:]
        target = temp["target"].values[-1]
        
        sequences.append(seq)
        targets.append(target)

X = np.array(sequences)
y = np.array(targets)

# salvar
np.save(os.path.join(base_path, "X_lstm.npy"), X)
np.save(os.path.join(base_path, "y_lstm.npy"), y)

print("Dados preparados:")
print("X shape:", X.shape)
print("y shape:", y.shape)