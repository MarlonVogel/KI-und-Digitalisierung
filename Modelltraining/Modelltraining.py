import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC


# =========================================================
# 1) PFADE
# =========================================================
data_path = Path(r"C:\Users\Marlon\Documents\KI und Digitalisierung\Datenanalyse\Faults.NNA")
var_path = Path(r"C:\Users\Marlon\Documents\KI und Digitalisierung\Datenanalyse\Faults27x7_var")

# Ordner für Ergebnisse
output_dir = Path(r"C:\Users\Marlon\Documents\KI und Digitalisierung\Modelltraining\Ergebnisse")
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
# 3) ZIELSPALTEN UND FEATURES DEFINIEREN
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

# One-Hot-Zielspalten -> eine Zielvariable
df["Fault_Type"] = df[target_cols].idxmax(axis=1)

X = df[feature_cols].copy()
y = df["Fault_Type"].copy()

print("\n--- Zielvariable erstellt ---")
print(y.value_counts())


# =========================================================
# 4) DATENQUALITÄT PRÜFEN
# =========================================================
if df[feature_cols].isnull().sum().sum() > 0:
    raise ValueError("Es wurden fehlende Werte in den Features gefunden.")

class_sum = df[target_cols].sum(axis=1)
if not (class_sum == 1).all():
    raise ValueError("Die One-Hot-Zielspalten sind ungültig: Nicht jede Zeile hat genau eine aktive Klasse.")

print("\n--- Datenprüfung erfolgreich ---")
print("Keine fehlenden Werte in den Features.")
print("One-Hot-Zielkodierung ist gültig.")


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
print("X_test: ", X_test.shape)
print("y_train:", y_train.shape)
print("y_test: ", y_test.shape)


# =========================================================
# 6) MODELLE DEFINIEREN
# =========================================================
models = {
    "Logistische_Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000))
    ]),

    "SVM_RBF": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", probability=True, random_state=42))
    ]),

    "Random_Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42
    ),

    "Gradient_Boosting": GradientBoostingClassifier(
        random_state=42
    )
}


# =========================================================
# 7) TRAINING UND BEWERTUNG
# =========================================================
results = []

best_model = None
best_model_name = None
best_macro_f1 = -1
best_y_pred = None

all_reports = []

for model_name, model in models.items():
    print("\n" + "=" * 70)
    print(f"Modell: {model_name}")
    print("=" * 70)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"Accuracy   : {acc:.4f}")
    print(f"Macro-F1   : {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")

    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)

    print("\nClassification Report:")
    print(report_text)

    results.append({
        "Modell": model_name,
        "Accuracy": acc,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1
    })

    # Klassifikationsbericht als Tabelle speichern
    report_df = pd.DataFrame(report_dict).transpose()
    report_df["Modell"] = model_name
    all_reports.append(report_df)

    # Bestes Modell nach Macro-F1 wählen
    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_model = model
        best_model_name = model_name
        best_y_pred = y_pred


# =========================================================
# 8) MODELLVERGLEICH SPEICHERN
# =========================================================
results_df = pd.DataFrame(results).sort_values(by="Macro_F1", ascending=False)

print("\n" + "=" * 70)
print("MODELLVERGLEICH")
print("=" * 70)
print(results_df)

results_df.to_csv(output_dir / "model_comparison.csv", index=False)

reports_df = pd.concat(all_reports)
reports_df.to_csv(output_dir / "classification_reports.csv")

print("\nGespeichert:")
print(output_dir / "model_comparison.csv")
print(output_dir / "classification_reports.csv")


# =========================================================
# 9) CONFUSION MATRIX DES BESTEN MODELLS
# =========================================================
print("\nBestes Modell:", best_model_name)

labels = sorted(y.unique())

cm = confusion_matrix(y_test, best_y_pred, labels=labels)

fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()
plt.show()
plt.close(fig)


# =========================================================
# 10) FEATURE IMPORTANCE, FALLS VERFÜGBAR
# =========================================================
feature_importance_saved = False

# Direktes Modell (z. B. Random Forest)
if hasattr(best_model, "feature_importances_"):
    importances = pd.Series(best_model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=False)
    feature_importance_saved = True

# Modell innerhalb einer Pipeline
elif hasattr(best_model, "named_steps") and "model" in best_model.named_steps:
    inner_model = best_model.named_steps["model"]
    if hasattr(inner_model, "feature_importances_"):
        importances = pd.Series(inner_model.feature_importances_, index=feature_cols)
        importances = importances.sort_values(ascending=False)
        feature_importance_saved = True

if feature_importance_saved:
    print("\n--- Top 15 wichtigste Features ---")
    print(importances.head(15))

    importances.to_csv(output_dir / "feature_importance.csv", header=["importance"])

    top15 = importances.head(15).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top15.index, top15.values)
    ax.set_title(f"Top 15 Feature Importances - {best_model_name}")
    ax.set_xlabel("Wichtigkeit")
    ax.set_ylabel("Feature")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()
    plt.close(fig)

    print("Gespeichert:", output_dir / "feature_importance.csv")
else:
    print("\nFür das beste Modell ist keine Feature Importance direkt verfügbar.")


# =========================================================
# 11) BESTES MODELL UND FEATURELISTE SPEICHERN
# =========================================================
joblib.dump(best_model, output_dir / "best_fault_classifier.pkl")
joblib.dump(feature_cols, output_dir / "feature_columns.pkl")

print("\n--- Modell gespeichert ---")
print(output_dir / "best_fault_classifier.pkl")
print(output_dir / "feature_columns.pkl")


# =========================================================
# 12) ZUSÄTZLICHE TESTVORHERSAGEN SPEICHERN
# =========================================================
prediction_df = X_test.copy()
prediction_df["True_Label"] = y_test.values
prediction_df["Predicted_Label"] = best_y_pred
prediction_df["Correct"] = prediction_df["True_Label"] == prediction_df["Predicted_Label"]

prediction_df.to_csv(output_dir / "test_predictions_best_model.csv", index=False)

print("Gespeichert:", output_dir / "test_predictions_best_model.csv")


# =========================================================
# 13) ABSCHLUSS
# =========================================================
print("\nTraining abgeschlossen.")
print("Bestes Modell:", best_model_name)
print("Beste Macro-F1:", round(best_macro_f1, 4))
print("Alle Ergebnisse liegen in:")
print(output_dir)