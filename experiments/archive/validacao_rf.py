import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# =========================================
# 1. CAMINHOS
# =========================================

base_path = r"C:\Users\eneid\OneDrive\Desktop\MESTRADOS\UFAPE\ISAAC_NEWTON\codigos_e_explicacoes"

input_file = os.path.join(base_path, "dataset_pre_eventos.csv")
output_file = os.path.join(base_path, "validacao_rf.xlsx")

# =========================================
# 2. CARREGAR DADOS
# =========================================

df = pd.read_csv(input_file, sep=';', decimal=',')

df["variation"] = pd.to_numeric(df["variation"], errors='coerce')
df["volume"] = pd.to_numeric(df["volume"], errors='coerce')
df["RSI"] = pd.to_numeric(df["RSI"], errors='coerce')

df = df.dropna()

# =========================================
# 3. TARGET
# =========================================

df["target"] = df["dia_relativo"].apply(lambda x: 1 if -5 <= x <= -1 else 0)

# =========================================
# 4. FEATURES
# =========================================

X = df[["variation", "volume", "RSI"]]
y = df["target"]

# =========================================
# 5. SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================================
# 6. MODELO
# =========================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# =========================================
# 7. PREVISÃO
# =========================================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# =========================================
# 8. RELATÓRIO
# =========================================

report_dict = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()

# =========================================
# 9. MATRIZ DE CONFUSÃO
# =========================================

conf_matrix = pd.DataFrame(
    confusion_matrix(y_test, y_pred),
    columns=["Prev_0", "Prev_1"],
    index=["Real_0", "Real_1"]
)

# =========================================
# 10. AUC
# =========================================

auc = roc_auc_score(y_test, y_prob)

auc_df = pd.DataFrame({"AUC": [auc]})

# =========================================
# 11. SALVAR EM EXCEL
# =========================================

with pd.ExcelWriter(output_file) as writer:
    report_df.to_excel(writer, sheet_name="classification_report")
    conf_matrix.to_excel(writer, sheet_name="confusion_matrix")
    auc_df.to_excel(writer, sheet_name="auc")

# =========================================
# 12. PRINT
# =========================================

print("\nArquivo salvo em:")
print(output_file)

print("\nRELATÓRIO:\n")
print(classification_report(y_test, y_pred))

print(f"\nAUC: {auc:.4f}")