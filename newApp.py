import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, auc, precision_recall_curve
)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# ===== CARREGAMENTO E ANÁLISE EXPLORATÓRIA =====
url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url)

print("DATASET INFO")
print(f"Shape: {df.shape}")
print(f"Valores nulos: {df.isnull().sum().sum()}")
print(f"\nBalanceamento das classes:")
print(df["Class"].value_counts(normalize=True))

# Visualizar desbalanceamento
plt.figure(figsize=(8, 4))
df["Class"].value_counts().plot(kind='bar')
plt.title("Distribuição de Classes")
plt.xlabel("Fraude (1) vs Normal (0)")
plt.ylabel("Quantidade")
plt.xticks(rotation=0)
plt.show()

# ===== PREPROCESSAMENTO =====
# Log transform apenas em Amount

df["Amount_log"] = np.log1p(df["Amount"])

scaler = StandardScaler()
df["Amount_scaled"] = scaler.fit_transform(df[["Amount_log"]])

# Preparar features e target
x = df.drop(columns=["Class", "Amount"])
y = df["Class"]

# Split com estratificação
x_train, x_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.3, random_state=42
)


# ===== TREINAR MODELOS COM DIFERENTES ESTRATÉGIAS =====

def avaliar_modelo(model, x_train, x_test, y_train, y_test, nome_modelo):
    #Função para treinar e avaliar modelo
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    y_pred_proba = model.predict_proba(x_test)[:, 1]
    
    print(f"\n{'='*50}")
    print(f"{nome_modelo}")
    print(f"{'='*50}")
    
    # Métricas importantes
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred)}")
    
    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    print(f"Matriz de Confusão:\n{cm}")
    
    return model, y_pred_proba, roc_auc


# 1. Sem balanceamento
print("\n1. SEM BALANCEAMENTO")
model_base = LogisticRegression(max_iter=1000, random_state=42)
model_base, _, roc_base = avaliar_modelo(
    model_base, x_train, x_test, y_train, y_test, 
    "Logistic Regression (Base)"
)


# 2. Com UNDERSAMPLING
print("\n2. COM UNDERSAMPLING")
fraudes = df[df["Class"] == 1]
normal = df[df["Class"] == 0].sample(n=len(fraudes), random_state=42)
df_under = pd.concat([fraudes, normal])

x_under = df_under.drop(columns=["Class", "Amount"])
y_under = df_under["Class"]
x_train_under, x_test_under, y_train_under, y_test_under = train_test_split(
    x_under, y_under, test_size=0.3, random_state=42, stratify=y_under
)

model_under = LogisticRegression(max_iter=1000, random_state=42)
model_under, _, roc_under = avaliar_modelo(
    model_under, x_train_under, x_test_under, y_train_under, y_test_under,
    "Logistic Regression (Undersampling)"
)


# 3. Com SMOTE
print("\n3. COM SMOTE")
smote = SMOTE(random_state=42)
x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)

model_smote = LogisticRegression(max_iter=1000, random_state=42)
model_smote, y_pred_proba_smote, roc_smote = avaliar_modelo(
    model_smote, x_train_smote, x_test, y_train_smote, y_test,
    "Logistic Regression (SMOTE)"
)


# 4. Random Forest com SMOTE (melhor performance e precisão)
print("\n4. RANDOM FOREST + SMOTE")
model_rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
model_rf, y_pred_proba_rf, roc_rf = avaliar_modelo(
    model_rf, x_train_smote, x_test, y_train_smote, y_test,
    "Random Forest (SMOTE)"
)


# ===== COMPARAÇÃO DE MODELOS =====
print("\nRESUMO COMPARATIVO (ROC-AUC):")
modelos = {
    "Logistic (Base)": roc_base,
    "Logistic (Undersampling)": roc_under,
    "Logistic (SMOTE)": roc_smote,
    "Random Forest (SMOTE)": roc_rf
}
for nome, score in sorted(modelos.items(), key=lambda x: x[1], reverse=True):
    print(f"{nome:.<40} {score:.4f}")


# ===== VISUALIZAR ROC CURVES =====
plt.figure(figsize=(10, 6))
fpr_smote, tpr_smote, _ = roc_curve(y_test, y_pred_proba_smote)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)

plt.plot(fpr_smote, tpr_smote, label=f'LR+SMOTE (AUC={roc_smote:.3f})', linewidth=2)
plt.plot(fpr_rf, tpr_rf, label=f'RF+SMOTE (AUC={roc_rf:.3f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Aleatório')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Curva ROC - Comparação de Modelos')
plt.legend()
plt.grid(alpha=0.3)
plt.show()