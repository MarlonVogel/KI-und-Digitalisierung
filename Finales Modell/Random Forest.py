import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
import json

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.ensemble import RandomForestClassifier


# =========================================================
# 1) PFADE
# =========================================================
data_path = Path(r"C:\Users\Marlon\Documents\KI und Digitalisierung\Datenanalyse\Faults.NNA")
var_path = Path(r"C:\Users\Marlon\Documents\KI und Digitalisierung\Datenanalyse\Faults27x7_var")

output_dir = Path(r"C:\Users\Marlon\Documents\KI und Digitalisierung\Finales Modell")
output_dir.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2) DATENSATZ LADEN
# =========================================================
with open(var_path, "r", encoding="utf-8") as f:
    columns = [line.strip() for line in f if line.strip()]

df = pd.read_csv(data_path, sep=r"\s+", header=None, names=columns)

print("\n--- Datensatz geladen ---")
print("Shape:", df.shape)


# =========================================================
# 3) FEATURES UND ZIELVARIABLE
# =========================================================
target_cols = [
    "Pastry",
    "Z_Scratch",
    "K_Scatch",
    "Stains",
    "Dirtiness",
    "Bumps",
    "Other_Faults"
]

feature_cols = [col for col in df.columns if col not in target_cols]

# One-Hot -> eine Zielvariable
df["Fault_Type"] = df[target_cols].idxmax(axis=1)

X = df[feature_cols].copy()
y = df["Fault_Type"].copy()

print("\n--- Klassenverteilung ---")
print(y.value_counts())


# =========================================================
# 4) DATENPRÜFUNG
# =========================================================
if X.isnull().sum().sum() > 0:
    raise ValueError("Es wurden fehlende Werte in den Features gefunden.")

class_sum = df[target_cols].sum(axis=1)
if not (class_sum == 1).all():
    raise ValueError("Fehler in der One-Hot-Zielkodierung: Nicht jede Zeile hat genau eine aktive Klasse.")

print("\n--- Datenprüfung erfolgreich ---")


# =========================================================
# 5) TRAIN-TEST-SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n--- Train-Test-Split ---")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)


# =========================================================
# 6) RANDOM-FOREST-TUNING (SCHRITT A)
# =========================================================
print("\n" + "=" * 70)
print("SCHRITT A: HYPERPARAMETER-TUNING RANDOM FOREST")
print("=" * 70)

rf = RandomForestClassifier(random_state=42, n_jobs=-1)

param_dist = {
    "n_estimators": [100, 200, 300, 400, 500, 700],
    "max_depth": [None, 5, 10, 15, 20, 30],
    "min_samples_split": [2, 5, 10, 15],
    "min_samples_leaf": [1, 2, 4, 6],
    "max_features": ["sqrt", "log2", None],
    "class_weight": [None, "balanced", "balanced_subsample"]
}

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_dist,
    n_iter=30,
    scoring="f1_macro",
    cv=5,
    verbose=2,
    random_state=42,
    n_jobs=-1,
    return_train_score=True
)

random_search.fit(X_train, y_train)

best_rf = random_search.best_estimator_
best_params = random_search.best_params_
best_cv_score = random_search.best_score_

print("\n--- Beste Parameter ---")
print(best_params)

print("\n--- Beste CV Macro-F1 ---")
print(round(best_cv_score, 4))


# =========================================================
# 7) FINALES MODELL BEWERTEN (SCHRITT B)
# =========================================================
print("\n" + "=" * 70)
print("SCHRITT B: FINALES MODELL TRAINIEREN UND BEWERTEN")
print("=" * 70)

y_pred = best_rf.predict(X_test)
y_proba = best_rf.predict_proba(X_test)

acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")
weighted_f1 = f1_score(y_test, y_pred, average="weighted")

print(f"Accuracy   : {acc:.4f}")
print(f"Macro-F1   : {macro_f1:.4f}")
print(f"Weighted-F1: {weighted_f1:.4f}")

report_text = classification_report(y_test, y_pred)
report_dict = classification_report(y_test, y_pred, output_dict=True)

print("\n--- Classification Report ---")
print(report_text)


# =========================================================
# 8) ERGEBNISSE SPEICHERN
# =========================================================
# Metriken speichern
metrics = {
    "Accuracy": float(acc),
    "Macro_F1": float(macro_f1),
    "Weighted_F1": float(weighted_f1),
    "Best_CV_Macro_F1": float(best_cv_score)
}

with open(output_dir / "rf_best_params.json", "w", encoding="utf-8") as f:
    json.dump(best_params, f, indent=4)

with open(output_dir / "rf_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
    f.write(report_text)

report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv(output_dir / "classification_report.csv")

print("\nGespeichert:")
print(output_dir / "rf_best_params.json")
print(output_dir / "rf_metrics.json")
print(output_dir / "classification_report.txt")
print(output_dir / "classification_report.csv")


# =========================================================
# 9) CONFUSION MATRIX PLOT + SPEICHERN
# =========================================================
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)

fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
ax.set_title("Confusion Matrix - Final Random Forest")
plt.tight_layout()
plt.savefig(output_dir / "confusion_matrix_final_rf.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

print("Gespeichert:", output_dir / "confusion_matrix_final_rf.png")


# =========================================================
# 10) FEATURE IMPORTANCE
# =========================================================
importances = pd.Series(best_rf.feature_importances_, index=feature_cols)
importances = importances.sort_values(ascending=False)

print("\n--- Top 15 wichtigste Features ---")
print(importances.head(15))

importances.to_csv(output_dir / "feature_importance.csv", header=["importance"])

top15 = importances.head(15).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(top15.index, top15.values)
ax.set_title("Top 15 Feature Importances - Final Random Forest")
ax.set_xlabel("Wichtigkeit")
ax.set_ylabel("Feature")
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir / "feature_importance_top15.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

print("Gespeichert:", output_dir / "feature_importance.csv")
print("Gespeichert:", output_dir / "feature_importance_top15.png")


# =========================================================
# 11) TESTVORHERSAGEN SPEICHERN
# =========================================================
proba_df = pd.DataFrame(
    y_proba,
    columns=best_rf.classes_,
    index=X_test.index
)

prediction_df = X_test.copy()
prediction_df["True_Label"] = y_test
prediction_df["Predicted_Label"] = y_pred
prediction_df["Correct"] = prediction_df["True_Label"] == prediction_df["Predicted_Label"]

prediction_df = prediction_df.join(proba_df)
prediction_df.to_csv(output_dir / "test_predictions_final_rf.csv", index=False)

print("Gespeichert:", output_dir / "test_predictions_final_rf.csv")


# =========================================================
# 12) MODELL UND FEATURELISTE SPEICHERN
# =========================================================
joblib.dump(best_rf, output_dir / "final_random_forest_model.pkl")
joblib.dump(feature_cols, output_dir / "feature_columns.pkl")
joblib.dump(sorted(y.unique()), output_dir / "class_labels.pkl")

print("Gespeichert:", output_dir / "final_random_forest_model.pkl")
print("Gespeichert:", output_dir / "feature_columns.pkl")
print("Gespeichert:", output_dir / "class_labels.pkl")


# =========================================================
# 13) OPTIONAL: ALLE CV-ERGEBNISSE SPEICHERN
# =========================================================
cv_results_df = pd.DataFrame(random_search.cv_results_)
cv_results_df.to_csv(output_dir / "random_search_cv_results.csv", index=False)

print("Gespeichert:", output_dir / "random_search_cv_results.csv")


# =========================================================
# 14) ABSCHLUSS
# =========================================================
print("\n" + "=" * 70)
print("FERTIG")
print("=" * 70)
print("Finales Modell: Random Forest")
print("Beste CV Macro-F1 :", round(best_cv_score, 4))
print("Test Accuracy     :", round(acc, 4))
print("Test Macro-F1     :", round(macro_f1, 4))
print("Ergebnisse liegen in:")
print(output_dir)