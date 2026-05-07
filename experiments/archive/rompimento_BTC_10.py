from binance.client import Client
import pandas as pd
import numpy as np
import os

# -----------------------------------
# 1. CONECTAR À BINANCE
# -----------------------------------
client = Client()

# -----------------------------------
# 2. COLETAR DADOS
# -----------------------------------
klines = client.get_historical_klines(
    "BTCUSDT",
    Client.KLINE_INTERVAL_1DAY,
    "1 Jul 2020",
    "31 Jan 2026"
)

# -----------------------------------
# 3. DATAFRAME
# -----------------------------------
df = pd.DataFrame(klines, columns=[
    "time","open","high","low","close","volume",
    "close_time","quote_asset_volume","num_trades",
    "taker_buy_base","taker_buy_quote","ignore"
])

df["time"] = pd.to_datetime(df["time"], unit='ms')
df["close"] = df["close"].astype(float)
df["high"] = df["high"].astype(float)
df["low"] = df["low"].astype(float)

df.set_index("time", inplace=True)

# =========================================
# 3.1 FEATURE ENGINEERING (NOVO)
# =========================================

# RSI (14 períodos)
delta = df["close"].diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()

rs = avg_gain / avg_loss

df["RSI"] = 100 - (100 / (1 + rs))

# MÉDIAS MÓVEIS
df["MA_7"] = df["close"].rolling(7).mean()
df["MA_25"] = df["close"].rolling(25).mean()
df["MA_99"] = df["close"].rolling(99).mean()
df = df.dropna()
# -----------------------------------
# 4. IDENTIFICAR FUNDO CORRETAMENTE (ÚNICA FONTE)
# -----------------------------------
min_dates = []
min_values = []

for i in range(len(df)):
    if i >= 30:
        window = df["low"].iloc[i-30:i]  # últimos 30 dias sem o atual
        min_value = window.min()
        min_date = window.idxmin()

        min_values.append(min_value)
        min_dates.append(min_date)
    else:
        min_values.append(np.nan)
        min_dates.append(pd.NaT)

df["min_30"] = min_values
df["min_date"] = min_dates

# -----------------------------------
# 5. VARIAÇÃO (CORRETA)
# -----------------------------------
df["variation"] = (df["high"] - df["min_30"]) / df["min_30"]

# -----------------------------------
# 6. CONDIÇÃO >= 10%
# -----------------------------------
df["above_10"] = df["variation"] >= 0.10

# -----------------------------------
# 7. DETECTAR CROSSING (EVENTO)
# -----------------------------------
df["event"] = (df["above_10"]) & (~df["above_10"].shift(1).fillna(False))

# -----------------------------------
# 8. FILTRAR EVENTOS
# -----------------------------------
events = df[df["event"]].copy()

# -----------------------------------
# 9. RESULTADO FINAL
# -----------------------------------
result = pd.DataFrame({
    "data_rompimento": events.index,
    "preco_rompimento": events["high"],
    "data_fundo": events["min_date"],
    "preco_fundo": events["min_30"],
   "variacao_%": events["variation"].round(4)
})

# -----------------------------------
# 10. EXIBIR RESULTADOS
# -----------------------------------
print("\n📈 EVENTOS IDENTIFICADOS:\n")
print(result)

# -----------------------------------
# 11. SALVAR CSV
# -----------------------------------
save_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

file_name = os.path.join(save_path, "eventos_completos_uptrend.csv")

result.to_csv(file_name, index=False)

print("\nArquivo salvo em:")
print(file_name)

# =========================================
# 12. EXTRAIR 30 DIAS ANTES DE CADA EVENTO
# =========================================

dataset = []

for event_date in events.index:
    
    # pegar os 30 dias anteriores
    window = df.loc[:event_date].iloc[-31:-1]  # exclui o dia do evento
    
    for i, (date, row) in enumerate(window.iterrows()):
        dataset.append({
            "data_evento": event_date,
            "dia_relativo": i - 30,
            "data": date,
            "close": row["close"],
            "high": row["high"],
            "low": row["low"],
            "volume": row["volume"],
            "RSI": row["RSI"],
            "MA_7": row["MA_7"],
            "MA_25": row["MA_25"],
            "MA_99": row["MA_99"],
            "min_30": row["min_30"],
            "variation": row["variation"]
        })

# criar dataframe final
dataset_df = pd.DataFrame(dataset)

# =========================================
# 13. SALVAR DATASET
# =========================================

file_name_dataset = os.path.join(save_path, "dataset_pre_eventos.csv")

dataset_df.to_csv(file_name_dataset, index=False, sep=';', decimal=',')

print("\n📊 DATASET DOS 30 DIAS ANTES DOS EVENTOS:\n")
print(dataset_df)

print("\nDataset de 30 dias salvo em:")
print(file_name_dataset)

