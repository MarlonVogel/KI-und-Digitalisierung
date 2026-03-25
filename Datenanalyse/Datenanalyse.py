import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# 1) Dateipfade anpassen
# =========================
data_path = Path("C:\\Users\\Marlon\\Documents\\KI und Digitalisierung\\Datenanalyse\\Faults.NNA")
var_path = Path("C:\\Users\\Marlon\\Documents\\KI und Digitalisierung\\Datenanalyse\\Faults27x7_var")



# =========================
# 2) Variablennamen laden
# =========================
with open(var_path, "r", encoding="utf-8") as f:
    columns = [line.strip() for line in f if line.strip()]

print("Anzahl Spaltennamen:", len(columns))
print("Spaltennamen:")
print(columns)

# =========================
# 3) Datensatz laden
# =========================
df = pd.read_csv(data_path, sep=r"\s+", header=None, names=columns)

print("\n--- Allgemeine Informationen ---")
print("Shape:", df.shape)
print(df.info())

print("\n--- Erste 5 Zeilen ---")
print(df.head())

# =========================
# 4) Zielspalten und Features trennen
# =========================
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

X = df[feature_cols].copy()
y_onehot = df[target_cols].copy()

print("\nAnzahl Features:", len(feature_cols))
print("Anzahl Zielspalten:", len(target_cols))

# =========================
# 5) Prüfen, ob One-Hot-Kodierung gültig ist
# =========================
class_sum = y_onehot.sum(axis=1)

print("\n--- Prüfung der Zielspalten ---")
print("Min. Anzahl aktiver Klassen pro Zeile:", class_sum.min())
print("Max. Anzahl aktiver Klassen pro Zeile:", class_sum.max())

invalid_rows = df[class_sum != 1]
print("Anzahl ungültiger Zeilen (sollte 0 sein):", len(invalid_rows))

# =========================
# 6) Eine einzige Zielvariable erzeugen
# =========================
df["Fault_Type"] = y_onehot.idxmax(axis=1)

print("\n--- Zielvariable Fault_Type ---")
print(df["Fault_Type"].head())

# =========================
# 7) Fehlende Werte prüfen
# =========================
print("\n--- Fehlende Werte ---")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

if missing_values.sum() == 0:
    print("Keine fehlenden Werte im Datensatz vorhanden.")

# =========================
# 8) Grundlegende Statistik
# =========================
print("\n--- Statistische Kennzahlen der Features ---")
print(X.describe().T)

# =========================
# 9) Klassenverteilung
# =========================
class_counts = df["Fault_Type"].value_counts().sort_values(ascending=False)

print("\n--- Klassenverteilung ---")
print(class_counts)

plt.figure(figsize=(10, 6))
class_counts.plot(kind="bar")
plt.title("Klassenverteilung der Fehlerarten")
plt.xlabel("Fehlerklasse")
plt.ylabel("Anzahl")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# =========================
# 10) Korrelationen
# =========================
corr = X.corr()

plt.figure(figsize=(16, 12))
plt.imshow(corr, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Korrelationskoeffizient")
plt.title("Korrelationsmatrix der Features")
plt.xticks(range(len(feature_cols)), feature_cols, rotation=90)
plt.yticks(range(len(feature_cols)), feature_cols)
plt.tight_layout()
plt.show()

# =========================
# 11) Stärkste Korrelationen anzeigen
# =========================
corr_pairs = corr.abs().where(np.triu(np.ones(corr.shape), k=1).astype(bool))
top_corr = (
    corr_pairs.stack()
    .sort_values(ascending=False)
    .head(15)
)

print("\n--- Top 15 stärkste Korrelationen zwischen Features ---")
print(top_corr)

# =========================
# 12) Histogramme ausgewählter Features
# =========================
selected_features = [
    "Pixels_Areas",
    "Sum_of_Luminosity",
    "Steel_Plate_Thickness",
    "LogOfAreas",
    "Orientation_Index",
    "Length_of_Conveyer"
]

for col in selected_features:
    plt.figure(figsize=(8, 5))
    plt.hist(df[col], bins=30)
    plt.title(f"Histogramm von {col}")
    plt.xlabel(col)
    plt.ylabel("Häufigkeit")
    plt.tight_layout()
    plt.show()

# =========================
# 13) Boxplots nach Fehlerklasse
# =========================
for col in ["Pixels_Areas", "Sum_of_Luminosity", "LogOfAreas", "Orientation_Index"]:
    plt.figure(figsize=(12, 6))
    df.boxplot(column=col, by="Fault_Type", rot=45)
    plt.title(f"{col} nach Fehlerklasse")
    plt.suptitle("")
    plt.xlabel("Fehlerklasse")
    plt.ylabel(col)
    plt.tight_layout()
    plt.show()

# =========================
# 14) Ausreißer grob über IQR prüfen
# =========================
print("\n--- Grobe Ausreißeranalyse mit IQR-Methode ---")
outlier_summary = []

for col in feature_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_summary.append((col, outliers))

outlier_df = pd.DataFrame(outlier_summary, columns=["Feature", "Anzahl_Ausreisser"])
outlier_df = outlier_df.sort_values(by="Anzahl_Ausreisser", ascending=False)

print(outlier_df.head(15))

# =========================
# 15) Mittelwerte je Klasse
# =========================
print("\n--- Mittelwerte der Features je Fehlerklasse ---")
class_means = df.groupby("Fault_Type")[feature_cols].mean()
print(class_means)

# =========================
# 16) Ergebnisdateien speichern
# =========================
class_counts.to_csv("class_counts.csv", header=["count"])
outlier_df.to_csv("outlier_summary.csv", index=False)
class_means.to_csv("class_means_by_fault_type.csv")

print("\nAnalyse abgeschlossen.")
print("Gespeicherte Dateien:")
print("- class_counts.csv")
print("- outlier_summary.csv")
print("- class_means_by_fault_type.csv")