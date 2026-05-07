import numpy as np
import os
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import classification_report, roc_auc_score

from config import DATA_PROCESSED, OUTPUTS

os.makedirs(OUTPUTS, exist_ok=True)

# =========================
# CARREGAR DADOS
# =========================

print("📥 Carregando dados...")

X_train = np.load(os.path.join(DATA_PROCESSED, "X_train_baseline.npy"))
X_test = np.load(os.path.join(DATA_PROCESSED, "X_test_baseline.npy"))
y_train = np.load(os.path.join(DATA_PROCESSED, "y_train_baseline.npy"))
y_test = np.load(os.path.join(DATA_PROCESSED, "y_test_baseline.npy"))

# =========================
# CALCULAR CLASS WEIGHT
# =========================

print("⚖️ Calculando pesos das classes...")

n_total = len(y_train)
n_0 = np.sum(y_train == 0)
n_1 = np.sum(y_train == 1)

weight_0 = n_total / (2 * n_0)
weight_1 = n_total / (2 * n_1)

class_weight = {0: weight_0, 1: weight_1}

print("Class weights:", class_weight)

# =========================
# MODELO
# =========================

print("🧠 Construindo modelo LSTM...")

model = Sequential([
    LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# =========================
# TREINO
# =========================

print("🚀 Treinando modelo...")

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=30,
    batch_size=32,
    class_weight=class_weight,  # 🔥 ESSENCIAL
    callbacks=[early_stop],
    verbose=1
)

# =========================
# PREDIÇÃO
# =========================

y_pred_prob = model.predict(X_test)

# =========================
# TESTAR DIFERENTES THRESHOLDS
# =========================

thresholds = [0.5, 0.4, 0.3, 0.25, 0.2]

results_text = ""

print("\n📊 Avaliação por threshold:")

for t in thresholds:
    print(f"\n--- Threshold = {t} ---")

    y_pred = (y_pred_prob >= t).astype(int)

    report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)
    auc = roc_auc_score(y_test, y_pred_prob)

    print(report)
    print(f"AUC: {auc:.4f}")

    results_text += f"\n--- Threshold = {t} ---\n"
    results_text += report
    results_text += f"\nAUC: {auc:.4f}\n"

# =========================
# SALVAR RESULTADOS
# =========================

results_path = os.path.join(OUTPUTS, "lstm_results_baseline.txt")

with open(results_path, "w") as f:
    f.write(results_text)

print(f"\n💾 Resultados salvos em: {results_path}")

# =========================
# GRÁFICO TREINO
# =========================

plt.figure()

plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")

plt.title("Treinamento LSTM (balanceado)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

graph_path = os.path.join(OUTPUTS, "lstm_training_baseline.png")
plt.savefig(graph_path)

print(f"📈 Gráfico salvo em: {graph_path}")

# =========================
# SALVAR MODELO
# =========================

model_path = os.path.join(OUTPUTS, "lstm_model_baseline.h5")
model.save(model_path)

print(f"💾 Modelo salvo em: {model_path}")