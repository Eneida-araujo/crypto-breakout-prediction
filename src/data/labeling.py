import pandas as pd

def create_labels(df, threshold=0.10, window=5):
    """
    Cria variável alvo:
    1 = haverá rompimento >= threshold nos próximos 'window' dias
    0 = não haverá
    """

    # máximo futuro (janela à frente)
    df["future_max"] = df["high"].rolling(window=window).max().shift(-window)

    # cálculo da variação futura
    df["future_return"] = (df["future_max"] - df["close"]) / df["close"]

    # label
    df["target"] = (df["future_return"] >= threshold).astype(int)

    return df