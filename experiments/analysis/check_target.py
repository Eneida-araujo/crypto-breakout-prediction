import pandas as pd

df = pd.read_csv("data/processed/BTCUSDT_dataset.csv")

print("Distribuição do target:")
print(df["target"].value_counts())

print("\nProporção de eventos:")
print(df["target"].mean())