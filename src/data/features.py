import pandas as pd

def add_features(df):

    # =========================================
    # RSI
    # =========================================

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # =========================================
    # MÉDIAS MÓVEIS
    # =========================================

    df["MA7"] = df["close"].rolling(7).mean()
    df["MA25"] = df["close"].rolling(25).mean()
    df["MA99"] = df["close"].rolling(99).mean()

    return df