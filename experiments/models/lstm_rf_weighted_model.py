import numpy as np
import os
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import classification_report, roc_auc_score, roc_curve, auc
from sklearn.metrics import precision_recall_curve, average_precision_score

from config import DATA_PROCESSED, OUTPUTS

os.makedirs(OUTPUTS, exist_ok=True)

# =========================
# CARREGAR DADOS
# =========================

print("📥 Carregando dados RF ponderado...")

X_train = np.load(os.path.join(DATA_PROCESSED, "X_train_weighted.npy"))
X_test = np.load(os.path.join(DATA_PROCESSED, "X_test_weighted.npy"))
y_train = np.load(os.path.join(DATA_PROCESSED, "y_train_weighted.npy"))
y_test = np.load(os.path.join(DATA_PROCESSED, "y_test_weighted.npy"))

# =========================
# CLASS WEIGHT
# =========================

n_total = len(y_train)
n_0 = np.sum(y_train == 0)
n_1 = np.sum(y_train == 1)

class_weight = {
    0: n_total / (2 * n_0),
    1: n_total / (2 * n_1)
}

print("⚖️ Class weight:", class_weight)

# =========================
# MODELO
# =========================

model = Sequential([
    LSTM(32, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.3),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# =========================
# TREINAMENTO
# =========================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

print("\n🚀 Treinando modelo ponderado...")

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=30,
    batch_size=32,
    class_weight=class_weight,
    callbacks=[early_stop],
    verbose=1
)

# =========================
# AVALIAÇÃO
# =========================

print("\n📊 Avaliação do modelo...")

y_pred_prob = model.predict(X_test)

thresholds = [0.5, 0.4, 0.3, 0.25, 0.2]

results_text = ""

for t in thresholds:
    print(f"\n--- Threshold {t} ---")
    
    y_pred = (y_pred_prob >= t).astype(int)

    report = classification_report(
    y_test,
    y_pred,
    zero_division=0
    )
    auc_score = roc_auc_score(y_test, y_pred_prob)

    print(report)
    print(f"AUC: {auc_score:.4f}")

    results_text += f"\n--- Threshold {t} ---\n"
    results_text += report
    results_text += f"\nAUC: {auc_score:.4f}\n"

# =========================
# CURVA ROC
# =========================

fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC - LSTM RF Weighted")
plt.legend()

plt.savefig(os.path.join(OUTPUTS, "roc_curve_rf_weighted.png"))

# =========================
# CURVA PRECISION-RECALL
# =========================

precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
ap_score = average_precision_score(y_test, y_pred_prob)

plt.figure()
plt.plot(recall, precision, label=f"AP = {ap_score:.2f}")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall - LSTM RF Weighted")
plt.legend()

plt.savefig(os.path.join(OUTPUTS, "precision_recall_rf_weighted.png"))

# =========================
# SALVAR RESULTADOS
# =========================

model.save(os.path.join(OUTPUTS, "lstm_rf_weighted_model.h5"))

with open(os.path.join(OUTPUTS, "lstm_rf_weighted_results.txt"), "w") as f:
    f.write(results_text)
    f.write(f"\nAUC final: {roc_auc}\n")
    f.write(f"AP (Average Precision): {ap_score}\n")

# =========================
# GRÁFICO DE TREINAMENTO
# =========================

plt.figure()
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Treinamento LSTM RF Weighted")
plt.legend()

plt.savefig(os.path.join(OUTPUTS, "lstm_training_rf_weighted.png"))

print("\n💾 Modelo, métricas e gráficos salvos!")
print("📈 ROC e Precision-Recall também salvos!")