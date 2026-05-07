from src.data.coleta_binance import get_binance_data
from src.data.features import add_features
from src.data.labeling import create_labels

def run_pipeline():

    df = get_binance_data()
    df = add_features(df)
    df = create_labels(df)

    df.to_csv("data/processed/btc_dataset.csv", index=False)

if __name__ == "__main__":
    run_pipeline()