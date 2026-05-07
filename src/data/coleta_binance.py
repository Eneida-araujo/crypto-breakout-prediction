import requests 
import pandas as pd
import time

def get_binance_data(symbol="BTCUSDT", interval="1d", start_str="2020-07-01", end_str="2026-01-31"):
    
    url = "https://api.binance.com/api/v3/klines"
    
    start_ts = int(pd.Timestamp(start_str).timestamp() * 1000)
    end_ts = int(pd.Timestamp(end_str).timestamp() * 1000)

    all_data = []

    while True:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ts,
            "endTime": end_ts,
            "limit": 1000
        }

        response = requests.get(url, params=params)
        data = response.json()

        if not data:
            break

        all_data.extend(data)

        start_ts = data[-1][0] + 1

        time.sleep(0.3)

        # parar se já alcançou o final
        if start_ts >= end_ts:
            break

        if len(data) < 1000:
            break

    df = pd.DataFrame(all_data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "trades",
        "taker_base_vol", "taker_quote_vol", "ignore"
    ])

    df["date"] = pd.to_datetime(df["open_time"], unit="ms")

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    return df[["date", "open", "high", "low", "close", "volume"]]