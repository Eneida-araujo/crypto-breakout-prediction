# Crypto Breakout Prediction using RF + RSI + LSTM
# Predição de Rompimentos em Criptoativos usando RF + RSI + LSTM

---

# 🇺🇸 ENGLISH VERSION

# Overview

This project proposes a hybrid artificial intelligence framework for predicting breakout events in cryptocurrency markets using temporal deep learning and latent-variable representations.

The proposed pipeline combines:

- Random Forest feature importance
- RSI momentum analysis
- Latent variable engineering
- Long Short-Term Memory (LSTM) neural networks
- Financial backtesting simulation

The objective is to identify temporal patterns associated with future breakout movements in BTCUSDT daily candles.

---

# Dataset

- Asset: BTCUSDT
- Source: Binance API
- Timeframe: 1D candles
- Collection period:
  - 2020-07-01 → 2026-01-31

---

# Original Features

The following variables were extracted and engineered from market data:

- close
- volume
- RSI
- MA7
- MA25
- MA99

---

# Target Engineering

The target variable was created to represent future breakout events.

For each candle:

1. The future maximum price (`future_max`) was calculated within a future temporal window.
2. The future return was computed using:

:contentReference[oaicite:0]{index=0}

3. Breakout labeling:

| Condition | Target |
|---|---|
| future_return ≥ 10% | 1 |
| otherwise | 0 |

Thus, the model learns to identify patterns that historically preceded strong upward movements.

---

# Temporal Learning Strategy

Unlike traditional machine learning approaches, the LSTM model learns temporal dependencies.

For each prediction:

- the model receives the previous 30 daily candles;
- sequential temporal patterns are analyzed;
- the output is the probability of a future breakout event.

Temporal window:

:contentReference[oaicite:1]{index=1}

---

# Temporal Split

The dataset was divided chronologically:

| Subset | Percentage |
|---|---|
| Training | 80% |
| Testing | 20% |

No temporal shuffling was applied to avoid data leakage.

---

# Experimental Pipeline

## 1. Baseline Model

Multivariate LSTM using all original features.

---

## 2. PCA Latent Variable

Dimensionality reduction using Principal Component Analysis.

---

## 3. P-value Latent Variable

Feature selection based on Logistic Regression statistical significance.

---

## 4. RF Top4 Latent Variable

Selection of the four most important variables using Random Forest importance.

---

## 5. RF Weighted Latent Variable

Weighted latent representation using normalized Random Forest feature importance.

---

## 6. RF + RSI Hybrid Model

Hybrid latent representation combining:
- Random Forest importance
- RSI momentum behavior
- Temporal LSTM learning

This model achieved the best overall performance.

---

# LSTM Architecture

The deep learning architecture includes:

- LSTM layer
- Dropout regularization
- Dense hidden layer
- Sigmoid output layer

Loss Function:
- Binary Crossentropy

Optimizer:
- Adam

---

# Evaluation Metrics

The following metrics were used:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Precision-Recall Curve

---

# Best Experimental Results

## RF + RSI + LSTM

| Metric | Result |
|---|---|
| ROC-AUC | 0.8298 |
| Precision | 0.41 |
| Recall | 0.47 |
| F1-score | 0.44 |

---

# Financial Backtesting

A one-year trading simulation was performed using daily candles.

## Trading Logic

Buy signal:
- breakout probability ≥ 0.25

Sell conditions:
- +10% take profit
- -3% stop loss
- maximum holding period of 10 days

---

# Backtesting Results

| Metric | Result |
|---|---|
| Initial Capital | R$1000 |
| Final Capital | R$1267.04 |
| Total Return | +26.70% |
| Buy & Hold Return | -13.46% |
| Number of Trades | 8 |
| Win Rate | 62.5% |
| Max Drawdown | -17.97% |

---

# Key Findings

The proposed hybrid model demonstrated the ability to:

- identify local breakout opportunities;
- outperform passive Buy & Hold strategy;
- generate positive returns during bearish market conditions;
- preserve temporal dynamics using latent representations.

---

# Project Structure

```text
crypto-breakout-prediction/
│
├── data/
├── experiments/
├── outputs/
├── notebooks/
├── README.md
├── requirements.txt
└── config.py
```

---

# Installation

```bash
pip install -r requirements.txt
```

---

# Running Experiments

Example:

```bash
python -m experiments.models.lstm_rf_rsi
```

Backtesting:

```bash
python -m experiments.analysis.trading_simulation
```

---

# 🇧🇷 VERSÃO EM PORTUGUÊS

# Visão Geral

Este projeto propõe uma arquitetura híbrida de inteligência artificial para predição de rompimentos no mercado de criptomoedas utilizando aprendizado profundo temporal e representações por variáveis latentes.

O pipeline proposto combina:

- importância de variáveis via Random Forest;
- análise de momentum via RSI;
- engenharia de variáveis latentes;
- redes neurais Long Short-Term Memory (LSTM);
- simulação financeira via backtesting.

O objetivo é identificar padrões temporais associados a futuros rompimentos nos candles diários do BTCUSDT.

---

# Dataset

- Ativo: BTCUSDT
- Fonte: API Binance
- Timeframe: candles diários (1D)
- Período coletado:
  - 01/07/2020 → 31/01/2026

---

# Features Originais

As seguintes variáveis foram utilizadas:

- close
- volume
- RSI
- MA7
- MA25
- MA99

---

# Engenharia do Target

O target foi criado para representar eventos futuros de rompimento.

Para cada candle:

1. Foi calculado o maior preço futuro (`future_max`) dentro de uma janela temporal futura.
2. O retorno futuro foi calculado utilizando:

:contentReference[oaicite:2]{index=2}

3. A marcação do target foi definida como:

| Condição | Target |
|---|---|
| future_return ≥ 10% | 1 |
| demais casos | 0 |

Dessa forma, o modelo aprende padrões históricos que antecederam movimentos fortes de alta.

---

# Estratégia Temporal do LSTM

Diferente de modelos tradicionais de machine learning, o LSTM aprende dependências temporais.

Para cada previsão:

- o modelo recebe os 30 candles diários anteriores;
- padrões temporais sequenciais são analisados;
- a saída representa a probabilidade de um rompimento futuro.

Janela temporal utilizada:

:contentReference[oaicite:3]{index=3}

---

# Divisão Temporal

O dataset foi dividido cronologicamente:

| Conjunto | Percentual |
|---|---|
| Treinamento | 80% |
| Teste | 20% |

Não foi realizado embaralhamento temporal para evitar vazamento de dados futuros.

---

# Pipeline Experimental

## 1. Modelo Baseline

LSTM multivariado utilizando todas as features originais.

---

## 2. Variável Latente PCA

Redução de dimensionalidade utilizando Principal Component Analysis.

---

## 3. Variável Latente P-value

Seleção de variáveis baseada em significância estatística via Regressão Logística.

---

## 4. Variável Latente RF Top4

Seleção das quatro variáveis mais importantes utilizando Random Forest.

---

## 5. Variável Latente RF Weighted

Representação latente ponderada utilizando importâncias normalizadas do Random Forest.

---

## 6. Modelo Híbrido RF + RSI

Representação híbrida combinando:
- importância do Random Forest;
- comportamento de momentum via RSI;
- aprendizado temporal via LSTM.

Este modelo apresentou o melhor desempenho geral.

---

# Arquitetura LSTM

A arquitetura utilizada contém:

- camada LSTM;
- regularização via Dropout;
- camada Dense intermediária;
- saída Sigmoid.

Função de perda:
- Binary Crossentropy

Otimizador:
- Adam

---

# Métricas Utilizadas

As seguintes métricas foram utilizadas:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Precision-Recall Curve

---

# Melhores Resultados Experimentais

## RF + RSI + LSTM

| Métrica | Resultado |
|---|---|
| ROC-AUC | 0.8298 |
| Precision | 0.41 |
| Recall | 0.47 |
| F1-score | 0.44 |

---

# Backtesting Financeiro

Foi realizada uma simulação operacional de 1 ano utilizando candles diários.

## Lógica Operacional

Sinal de compra:
- probabilidade de rompimento ≥ 0.25

Condições de venda:
- take profit de +10%;
- stop loss de -3%;
- tempo máximo de permanência de 10 dias.

---

# Resultados do Backtesting

| Métrica | Resultado |
|---|---|
| Capital Inicial | R$1000 |
| Capital Final | R$1267.04 |
| Retorno Total | +26.70% |
| Buy & Hold | -13.46% |
| Número de Trades | 8 |
| Win Rate | 62.5% |
| Max Drawdown | -17.97% |

---

# Principais Conclusões

O modelo híbrido proposto demonstrou capacidade de:

- identificar oportunidades locais de rompimento;
- superar a estratégia passiva Buy & Hold;
- gerar retorno positivo em mercado de queda;
- preservar dependências temporais relevantes através de variáveis latentes.

---

# Estrutura do Projeto

```text
crypto-breakout-prediction/
│
├── data/
├── experiments/
├── outputs/
├── notebooks/
├── README.md
├── requirements.txt
└── config.py
```

---

# Instalação

```bash
pip install -r requirements.txt
```

---

# Execução

Treinamento:

```bash
python -m experiments.models.lstm_rf_rsi
```

Backtesting:

```bash
python -m experiments.analysis.trading_simulation
```

---

# Autor

Eneida Glauce de Araújo Medeiros

---

# Finalidade Acadêmica

Este repositório foi desenvolvido para fins acadêmicos e científicos envolvendo:

- inteligência artificial;
- aprendizado profundo temporal;
- finanças quantitativas;
- predição de rompimentos em criptomoedas.