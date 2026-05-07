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

# =========================================
# CRIAR SEQUÊNCIAS PREDITIVAS
# =========================================

X = []
y = []

for event in df["data_evento"].unique():
    temp = df[df["data_evento"] == event].sort_values("dia_relativo")
    
    # precisamos garantir sequência completa
    if len(temp) >= 30:
        
        # usar apenas até o dia -5
        seq = temp[temp["dia_relativo"] <= -5]
        
        if len(seq) >= 25:  # garante tamanho mínimo
            seq = seq[["variation", "volume", "RSI"]].values[-25:]
            
            X.append(seq)
            
            # como esse dataset já contém eventos reais:
            y.append(1)

X = np.array(X)
y = np.array(y)

# salvar
np.save(os.path.join(base_path, "X_lstm_pred.npy"), X)
np.save(os.path.join(base_path, "y_lstm_pred.npy"), y)

print("Dados preditivos:")
print("X shape:", X.shape)
print("y shape:", y.shape)
