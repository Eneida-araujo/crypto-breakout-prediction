import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

from config import DATA_PROCESSED, OUTPUTS

os.makedirs(OUTPUTS, exist_ok=True)

# =====================================================
# CONFIGURAÇÕES DO BACKTEST
# =====================================================

INITIAL_CAPITAL = 1000.0

THRESHOLD = 0.25

TARGET_PROFIT = 0.10      # +10%
STOP_LOSS = -0.03         # -3%

MAX_HOLD = 10             # máximo 10 dias

TRADING_FEE = 0.001       # 0.1%

BACKTEST_DAYS = 365       # 1 ano

# =====================================================
# CARREGAR DATASET
# =====================================================

print("📥 Carregando dataset...")

df = pd.read_csv(
    os.path.join(DATA_PROCESSED, "BTCUSDT_dataset.csv")
)

df = df.dropna().reset_index(drop=True)

# =====================================================
# CONVERTER DATA
# =====================================================

df["date"] = pd.to_datetime(df["date"])

# =====================================================
# PEGAR ÚLTIMO ANO
# =====================================================

df = df.tail(BACKTEST_DAYS + 50).reset_index(drop=True)

print("\n📅 Período do backtest:")

print(df["date"].iloc[0])
print(df["date"].iloc[-1])

# =====================================================
# CARREGAR MODELO
# =====================================================

print("\n📥 Carregando modelo RF + RSI...")

model = load_model(
    os.path.join(OUTPUTS, "lstm_rf_rsi_model.h5")
)

# =====================================================
# CARREGAR X_TEST
# =====================================================

X_test = np.load(
    os.path.join(DATA_PROCESSED, "X_test_rf_rsi.npy")
)

# pegar somente último ano
X_test = X_test[-BACKTEST_DAYS:]

# alinhar índices
start_idx = len(df) - len(X_test)

# =====================================================
# PREDIÇÕES
# =====================================================

print("\n🔮 Gerando previsões...")

y_pred_prob = model.predict(X_test).flatten()

# =====================================================
# BACKTEST
# =====================================================

print("\n🚀 Iniciando backtest...")

capital = INITIAL_CAPITAL

capital_curve = [capital]

monthly_results = {}

trades = []

position_open = False

i = 0

while i < len(y_pred_prob):

    prob = y_pred_prob[i]

    current_date = df["date"].iloc[start_idx + i]

    current_month = current_date.strftime("%Y-%m")

    # =====================================================
    # ENTRADA
    # =====================================================

    if prob >= THRESHOLD and not position_open:

        entry_date = current_date

        entry_price = df["close"].iloc[start_idx + i]

        entry_price_fee = entry_price * (1 + TRADING_FEE)

        invested_capital = capital

        position_open = True

        trade_closed = False

        # =====================================================
        # MONITORAR OPERAÇÃO
        # =====================================================

        for j in range(1, MAX_HOLD + 1):

            if i + j >= len(y_pred_prob):
                break

            exit_date = df["date"].iloc[start_idx + i + j]

            exit_price = df["close"].iloc[start_idx + i + j]

            exit_price_fee = exit_price * (1 - TRADING_FEE)

            return_pct = (
                exit_price_fee - entry_price_fee
            ) / entry_price_fee

            result_brl = invested_capital * return_pct

            # =====================================================
            # TAKE PROFIT
            # =====================================================

            if return_pct >= TARGET_PROFIT:

                capital += result_brl

                trades.append({
                    "entry_date": entry_date,
                    "exit_date": exit_date,
                    "type": "TAKE_PROFIT",
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "return_pct": round(return_pct * 100, 2),
                    "profit_brl": round(result_brl, 2),
                    "capital_after_trade": round(capital, 2)
                })

                capital_curve.append(capital)

                monthly_results[current_month] = (
                    monthly_results.get(current_month, 0)
                    + result_brl
                )

                position_open = False

                i += j

                trade_closed = True

                break

            # =====================================================
            # STOP LOSS
            # =====================================================

            elif return_pct <= STOP_LOSS:

                capital += result_brl

                trades.append({
                    "entry_date": entry_date,
                    "exit_date": exit_date,
                    "type": "STOP_LOSS",
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "return_pct": round(return_pct * 100, 2),
                    "profit_brl": round(result_brl, 2),
                    "capital_after_trade": round(capital, 2)
                })

                capital_curve.append(capital)

                monthly_results[current_month] = (
                    monthly_results.get(current_month, 0)
                    + result_brl
                )

                position_open = False

                i += j

                trade_closed = True

                break

        # =====================================================
        # SAÍDA POR TEMPO
        # =====================================================

        if not trade_closed:

            final_idx = min(i + MAX_HOLD, len(y_pred_prob)-1)

            exit_date = df["date"].iloc[start_idx + final_idx]

            exit_price = df["close"].iloc[start_idx + final_idx]

            exit_price_fee = exit_price * (1 - TRADING_FEE)

            return_pct = (
                exit_price_fee - entry_price_fee
            ) / entry_price_fee

            result_brl = invested_capital * return_pct

            capital += result_brl

            trades.append({
                "entry_date": entry_date,
                "exit_date": exit_date,
                "type": "TIME_EXIT",
                "entry_price": entry_price,
                "exit_price": exit_price,
                "return_pct": round(return_pct * 100, 2),
                "profit_brl": round(result_brl, 2),
                "capital_after_trade": round(capital, 2)
            })

            capital_curve.append(capital)

            monthly_results[current_month] = (
                monthly_results.get(current_month, 0)
                + result_brl
            )

            position_open = False

            i += MAX_HOLD

    else:
        i += 1

# =====================================================
# RESULTADOS GERAIS
# =====================================================

print("\n================================")
print("📊 RESULTADO FINAL DO BACKTEST")
print("================================")

total_return_pct = (
    (capital - INITIAL_CAPITAL)
    / INITIAL_CAPITAL
) * 100

total_profit_brl = capital - INITIAL_CAPITAL

num_trades = len(trades)

wins = sum(
    1 for t in trades
    if t["profit_brl"] > 0
)

losses = sum(
    1 for t in trades
    if t["profit_brl"] <= 0
)

win_rate = (
    wins / num_trades
    if num_trades > 0 else 0
)

# =====================================================
# BUY & HOLD
# =====================================================

entry_bh = df["close"].iloc[start_idx]

final_bh = df["close"].iloc[-1]

return_bh_pct = (
    (final_bh - entry_bh)
    / entry_bh
) * 100

capital_bh = INITIAL_CAPITAL * (
    1 + return_bh_pct / 100
)

# =====================================================
# DRAWDOWN
# =====================================================

capital_array = np.array(capital_curve)

running_max = np.maximum.accumulate(capital_array)

drawdown = (
    capital_array - running_max
) / running_max

max_drawdown = np.min(drawdown) * 100

# =====================================================
# PRINT FINAL
# =====================================================

print(f"\n📅 Início: {df['date'].iloc[start_idx]}")
print(f"📅 Final: {df['date'].iloc[-1]}")

print(f"\n💰 Capital Inicial: R${INITIAL_CAPITAL:.2f}")

print(f"💰 Capital Final IA: R${capital:.2f}")

print(f"📈 Retorno IA: {total_return_pct:.2f}%")

print(f"💵 Lucro IA: R${total_profit_brl:.2f}")

print("\n==============================")

print(f"\n📈 Buy & Hold Final: R${capital_bh:.2f}")

print(f"📉 Retorno Buy & Hold: {return_bh_pct:.2f}%")

print("\n==============================")

print(f"\n🔁 Número de Trades: {num_trades}")

print(f"✅ Trades Positivos: {wins}")

print(f"❌ Trades Negativos: {losses}")

print(f"🎯 Win Rate: {win_rate:.2%}")

print(f"📉 Max Drawdown: {max_drawdown:.2f}%")

# =====================================================
# SALVAR TRADES DETALHADOS
# =====================================================

trades_df = pd.DataFrame(trades)

trades_df.to_csv(
    os.path.join(OUTPUTS, "trades_detailed.csv"),
    index=False
)

# =====================================================
# RESULTADO MENSAL
# =====================================================

monthly_df = pd.DataFrame([
    {
        "month": month,
        "profit_brl": round(value, 2),
        "profit_pct": round(
            (value / INITIAL_CAPITAL) * 100,
            2
        )
    }
    for month, value in monthly_results.items()
])

monthly_df.to_csv(
    os.path.join(OUTPUTS, "monthly_results.csv"),
    index=False
)

# =====================================================
# SALVAR RESUMO
# =====================================================

with open(
    os.path.join(OUTPUTS, "backtest_summary.txt"),
    "w",
    encoding="utf-8"
) as f:

    f.write("BACKTEST RF + RSI LSTM\n")
    f.write("==========================\n\n")

    f.write(f"Início: {df['date'].iloc[start_idx]}\n")
    f.write(f"Final: {df['date'].iloc[-1]}\n\n")

    f.write(f"Capital Inicial: R${INITIAL_CAPITAL:.2f}\n")
    f.write(f"Capital Final IA: R${capital:.2f}\n")
    f.write(f"Lucro IA: R${total_profit_brl:.2f}\n")
    f.write(f"Retorno IA: {total_return_pct:.2f}%\n\n")

    f.write(f"Buy & Hold: R${capital_bh:.2f}\n")
    f.write(f"Retorno Buy & Hold: {return_bh_pct:.2f}%\n\n")

    f.write(f"Trades: {num_trades}\n")
    f.write(f"Win Rate: {win_rate:.2%}\n")
    f.write(f"Max Drawdown: {max_drawdown:.2f}%\n")

# =====================================================
# EQUITY CURVE
# =====================================================

plt.figure(figsize=(12, 6))

plt.plot(capital_curve)

plt.title("Equity Curve - RF + RSI LSTM")

plt.xlabel("Trades")

plt.ylabel("Capital (R$)")

plt.grid()

plt.savefig(
    os.path.join(OUTPUTS, "equity_curve.png")
)

# =====================================================
# RESULTADO MENSAL
# =====================================================

plt.figure(figsize=(12, 6))

plt.bar(
    monthly_df["month"],
    monthly_df["profit_brl"]
)

plt.xticks(rotation=45)

plt.title("Resultado Mensal (R$)")

plt.xlabel("Mês")

plt.ylabel("Lucro / Prejuízo (R$)")

plt.grid()

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUTS, "monthly_results.png")
)

print("\n💾 Arquivos salvos com sucesso!")

print("📊 trades_detailed.csv")
print("📊 monthly_results.csv")
print("📈 equity_curve.png")
print("📈 monthly_results.png")
print("📄 backtest_summary.txt")