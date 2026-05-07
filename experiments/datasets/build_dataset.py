import os
import pandas as pd

from config import DATA_RAW, DATA_PROCESSED   

os.makedirs(DATA_RAW, exist_ok=True)
os.makedirs(DATA_PROCESSED, exist_ok=True)

from src.data.coleta_binance import get_binance_data
from src.data.features import add_features
from src.data.labeling import create_labels


def build_dataset(symbol="BTCUSDT", start_date="2020-07-01", end_date="2026-01-31"):

    print("🔄 Iniciando coleta de dados...")

    df = get_binance_data(symbol=symbol, start_str=start_date, end_str=end_date)

    # =========================================
    # SALVAR RAW
    # =========================================

    raw_path = os.path.join(DATA_RAW, f"{symbol}_raw.csv")
    df.to_csv(raw_path, index=False)

    print(f"📁 Dados brutos salvos em: {raw_path}")

    # =========================================
    # FEATURES
    # =========================================

    print("⚙️ Gerando features...")

    df = add_features(df)

    # =========================================
    # LABEL
    # =========================================

    print("🏷️ Criando labels de rompimento...")

    df = create_labels(df, threshold=0.10, window=5)

    # =========================================
    # FILTRO DO PERÍODO DO EXPERIMENTO
    # =========================================

    df["date"] = pd.to_datetime(df["date"])

    df = df[
        (df["date"] >= "2020-11-01") &
        (df["date"] <= "2026-01-31")
    ]

    # =========================================
    # LIMPEZA
    # =========================================

    print("🧹 Limpando dados...")

    df = df.dropna().reset_index(drop=True)

    # =========================================
    # SALVAR FINAL
    # =========================================

    processed_path = os.path.join(DATA_PROCESSED, f"{symbol}_dataset.csv")
    df.to_csv(processed_path, index=False)

    print("✅ Dataset final criado com sucesso!")
    print(f"📁 Dataset salvo em: {processed_path}")

    print("\n📊 RESUMO:")
    print(df.head())
    print(f"\nTotal de linhas: {len(df)}")


if __name__ == "__main__":
    build_dataset()