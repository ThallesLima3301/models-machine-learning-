"""
ia_profissional.py
Pipeline profissional de ML para seu dataset Vendas.xlsx

Recursos:
- Pipeline completo e robusto
- OneHotEncoder compatível com sklearn >= 1.5 (sparse_output=False)
- ColumnTransformer + Scaling
- Modelos: LogReg, DecisionTree, RF, XGBoost
- GridSearchCV + StratifiedKFold
- ROC AUC, Confusion Matrix, Feature Importance
- SHAP (explicabilidade)
- Salva modelos e gráficos
"""

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# CONFIGURAÇÕES
RANDOM_STATE = 42
os.makedirs("img", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1) Carregar dados
df = pd.read_excel("csv/Vendas.xlsx")  # ajuste o path conforme sua pasta

# PrecoUnitario(vírgula → ponto)
df["PrecoUnitario"] = (
    df["PrecoUnitario"].astype(str).str.replace(",", ".").str.replace(" ", "")
)
df["PrecoUnitario"] = pd.to_numeric(df["PrecoUnitario"], errors="coerce")

# datas
df["Data da Venda"] = pd.to_datetime(df["Data da Venda"], dayfirst=True, errors="coerce")
df["Mes"] = df["Data da Venda"].dt.month
df["Ano"] = df["Data da Venda"].dt.year

# alvo
df["AltaVenda"] = (df["Qtd. Vendida"] >= 3).astype(int)

# 2) Remover Leakage
candidate_cols = [
    "Categoria", "Marca", "País", "Continente",
    "Mes", "Ano", "PrecoUnitario"
]

df = df.dropna(subset=candidate_cols + ["AltaVenda"])

X = df[candidate_cols].copy()
y = df["AltaVenda"]

# 3) Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    stratify=y, random_state=RANDOM_STATE
)

# 4) Preprocessamento
cat_cols = ["Categoria", "Marca", "País", "Continente"]
num_cols = ["Mes", "Ano", "PrecoUnitario"]

ohe = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False   
)
scaler = StandardScaler()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", scaler, num_cols),
        ("cat", ohe, cat_cols),
    ],
    remainder="drop"
)

# filtrando preprocessor para capturar feature_names
preprocessor.fit(X_train)

# DatafFrames transformados
X_train_p = pd.DataFrame(
    preprocessor.transform(X_train),
    columns=(
        num_cols +
        list(preprocessor.named_transformers_["cat"].get_feature_names_out(cat_cols))
    ),
    index=X_train.index
)

X_test_p = pd.DataFrame(
    preprocessor.transform(X_test),
    columns=X_train_p.columns,
    index=X_test.index
)

# 5) Modelos
pipe_logreg = Pipeline([
    ("pre", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
])

pipe_tree = Pipeline([
    ("pre", preprocessor),
    ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))
])

pipe_rf = Pipeline([
    ("pre", preprocessor),
    ("clf", RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

pipe_xgb = Pipeline([
    ("pre", preprocessor),
    ("clf", XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=RANDOM_STATE
    ))
])

# 6) Baseline com Cross-Validation
print("\n--- Treinamento rápido (baseline 5-fold CV) ---\n")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

models = {
    "LogisticRegression": pipe_logreg,
    "DecisionTree": pipe_tree,
    "RandomForest": pipe_rf,
    "XGBoost": pipe_xgb
}

baseline_scores = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv,
                             scoring="accuracy", n_jobs=-1)
    baseline_scores[name] = scores.mean()
    print(f"{name}: CV mean acc = {scores.mean():.4f} (+/- {scores.std():.4f})")

# 7) GridSearch (RandomForest e XGBoost)
print("\n--- GridSearchCV: RF e XGB ---\n")

rf_param_grid = {
    "clf__n_estimators": [100, 200],
    "clf__max_depth": [None, 8, 16],
    "clf__min_samples_split": [2, 5],
}

xgb_param_grid = {
    "clf__n_estimators": [100, 200],
    "clf__max_depth": [3, 6],
    "clf__learning_rate": [0.05, 0.1],
}

gs_rf = GridSearchCV(pipe_rf, rf_param_grid, cv=cv,
                     scoring="accuracy", n_jobs=-1, verbose=1)
gs_rf.fit(X_train, y_train)

gs_xgb = GridSearchCV(pipe_xgb, xgb_param_grid, cv=cv,
                      scoring="accuracy", n_jobs=-1, verbose=1)
gs_xgb.fit(X_train, y_train)

print("Best RF:", gs_rf.best_params_)
print("Best XGB:", gs_xgb.best_params_)

best_rf = gs_rf.best_estimator_
best_xgb = gs_xgb.best_estimator_

best_rf.fit(X_train, y_train)
best_xgb.fit(X_train, y_train)
pipe_logreg.fit(X_train, y_train)
pipe_tree.fit(X_train, y_train)

# salvando modelos
joblib.dump(best_rf, "models/best_rf.joblib")
joblib.dump(best_xgb, "models/best_xgb.joblib")
joblib.dump(pipe_logreg, "models/logreg.joblib")
joblib.dump(pipe_tree, "models/tree.joblib")

# 8) Avaliação no Teste
def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
    except:
        y_proba = None

    acc = accuracy_score(y_test, y_pred)

    print(f"\n===== {name} =====")
    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:\n", cm)

    if y_proba is not None:
        try:
            auc = roc_auc_score(y_test, y_proba)
            print("ROC AUC:", auc)
        except:
            pass

    return acc, y_pred, y_proba, cm

results = {}
for name, model in [
    ("LogReg", pipe_logreg),
    ("DecisionTree", pipe_tree),
    ("RandomForest", best_rf),
    ("XGBoost", best_xgb)
]:
    acc, y_pred, y_proba, cm = evaluate(name, model, X_test, y_test)
    results[name] = {"acc": acc, "proba": y_proba, "cm": cm}

# 9) Comparação das acurácias
plt.figure(figsize=(8,5))
names = list(results.keys())
accs = [results[n]["acc"] for n in names]

bars = plt.bar(names, accs, color=sns.color_palette("pastel", len(names)))
plt.ylim(0, 1)

for bar, a in zip(bars, accs):
    plt.text(bar.get_x()+bar.get_width()/2, a+0.01, f"{a:.3f}", ha="center")

plt.title("Comparação de Acurácia dos Modelos")
plt.tight_layout()
plt.savefig("img/comparacao_modelos_profissional.png", dpi=300)
plt.close()

# 10) ROC Curves
plt.figure(figsize=(8,6))
for name in names:
    proba = results[name]["proba"]
    if proba is not None:
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

plt.plot([0,1], [0,1], "k--")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curves")
plt.legend()
plt.tight_layout()
plt.savefig("img/roc_curves.png", dpi=300)
plt.close()

# 11) Importância das Features
feat_names = X_train_p.columns.tolist()

rf_imp = best_rf.named_steps["clf"].feature_importances_
xgb_imp = best_xgb.named_steps["clf"].feature_importances_

fi_df = pd.DataFrame({
    "RandomForest": rf_imp,
    "XGBoost": xgb_imp
}, index=feat_names)

fi_df = fi_df.sort_values("RandomForest", ascending=False).head(20)

fi_df.plot(kind="bar", figsize=(12,6))
plt.title("Importância das Features (RF vs XGB)")
plt.tight_layout()
plt.savefig("img/importancia_features_profissional.png", dpi=300)
plt.close()

# 12) Confusion Matrices
def plot_confusion(cm, title, fname):
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.ylabel("True")
    plt.xlabel("Pred")
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

for name in names:
    plot_confusion(results[name]["cm"],
                   f"Confusion Matrix - {name}",
                   f"img/confusion_{name}.png")

# 13) SHAP (opcional)
try:
    import shap

    print("\nExecutando SHAP...")

    sample = X_test.sample(n=min(400, X_test.shape[0]), random_state=RANDOM_STATE)
    sample_p = preprocessor.transform(sample)
    sample_df = pd.DataFrame(sample_p, columns=feat_names)

    # SHAP RF
    explainer_rf = shap.TreeExplainer(best_rf.named_steps["clf"])
    shap_values_rf = explainer_rf.shap_values(sample_df)
    shap.summary_plot(shap_values_rf, sample_df, show=False)
    plt.savefig("img/shap_summary_rf.png", dpi=300)
    plt.close()

    # SHAP XGB
    explainer_xgb = shap.TreeExplainer(best_xgb.named_steps["clf"])
    shap_values_xgb = explainer_xgb.shap_values(sample_df)
    shap.summary_plot(shap_values_xgb, sample_df, show=False)
    plt.savefig("img/shap_summary_xgb.png", dpi=300)
    plt.close()

    print("SHAP gerado com sucesso.")

except Exception as e:
    print("SHAP não pôde ser executado:", str(e))

# 14) tesumo final
print("\n--- RESUMO FINAL ---")
for name in names:
    print(f"{name}: accuracy = {results[name]['acc']:.4f}")

print("\nResultados completos em: pasta img/ e models/")
