# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score
from catboost import CatBoostClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import precision_recall_curve, roc_curve, auc


# CSV-Datei einlesen (Trennzeichen = Semikolon, Dezimaltrennzeichen = Komma, Zeichencodierung = Latin1)
df = pd.read_csv('***',
                 sep=';',
                 decimal=',',
                 encoding='latin1')

X = df.drop(columns=['KZ_WIEDERANLAGE'])  # Eingabevariablen
y = df['KZ_WIEDERANLAGE']                 # Zielvariable (binär: 0 = keine Wiederanlage, 1 = Wiederanlage)

# Kategorische Spalten identifizieren und fehlende Werte mit 'missing' auffüllen
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
X[cat_cols] = X[cat_cols].fillna('missing')

# Numerische Spalten identifizieren und fehlende Werte mit Median der jeweiligen Spalte auffüllen
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
X[num_cols] = X[num_cols].fillna(X[num_cols].median())

# Aufteilung des Datensatzes in Trainings- und Testdaten (80/20)
# stratify=y stellt sicher, dass das Klassenverhältnis in beiden Teilmengen gleich bleibt
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Beste Hyperparameter (durch Optuna ermittelt)
best_params = {
    'iterations': 415,                   # Anzahl der Boosting-Runden 
    'learning_rate': 0.634,              # Lernrate 
    'depth': 5,                          # Maximale Tiefe der Entscheidungsbäume
    'l2_leaf_reg': 7.1255,               # L2-Regularisierung zur Vermeidung von Overfitting
    'bagging_temperature': 0.00579,      # Stochastikparameter 
    'random_seed': 42,                   # Reproduzierbarkeit
    'eval_metric': 'AUC',                # Optimierungsziel während des Trainings
    'auto_class_weights': 'Balanced',    # Automatische Gewichtung bei Klassenungleichgewicht
    'verbose': 0                         # Keine Ausgabe während des Trainings
}

# Modell initialisieren und trainieren, kategorische Features werden nativ übergeben
model = CatBoostClassifier(**best_params, cat_features=cat_cols)

# Modelltraining mit Validierung auf dem Testset (Early Stopping, wennn ionnerhalb 50 Runden keine Verbesserung)
model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)

# Wahrscheinlichkeitsvorhersagen für die positive Klasse (Wiederanlage = 1)
y_probs = model.predict_proba(X_test)[:, 1]

# Schwellenwert (durch Precision-Recall-Optimierung gewählt)
optimal_threshold = 0.6987
y_preds = (y_probs >= optimal_threshold).astype(int)

# Berechnung Klassifikationsmetriken
roc_auc = roc_auc_score(y_test, y_probs)  # Flächeninhalt unter der ROC-Kurve
f1 = f1_score(y_test, y_preds)            # Berechnung F1-Score

# Ausgabe der Ergebnisse
print(f"\n ROC AUC: {roc_auc:.4f}")
print(f" F1-Score: {f1:.4f}")

# Top-N Analyse
# Gesamtanzahl der positiven Klassen im Testdatensatz
total_ones = y_test.sum()

# Festlegung von Top-N: genau so viele Top-Prognosen, wie es tatsächlich 1en im Testset gibt
top_n = total_ones

# Indizes der höchsten vorhergesagten Wahrscheinlichkeiten (absteigend sortiert)
top_indices = np.argsort(y_probs)[::-1][:top_n]

# Zählt, wie viele der Top-N Prognosen tatsächlich positive Wiederanlagen waren
top_n_true_ones = y_test.iloc[top_indices].sum()

# Ausgabe der Ergebnisse
print(f" Gesamte 1en im Test: {int(total_ones)}")
print(f" 1en in Top {top_n:,}: {int(top_n_true_ones)} ({100 * top_n_true_ones/top_n:.2f} %)")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_probs)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f'Classifier (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('False Positive Rate (Positive label: 1)')
plt.ylabel('True Positive Rate (Positive label: 1)')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

# Precision-Recall-Kurve berechnen
precision, recall, _ = precision_recall_curve(y_test, y_probs)

# PR-AUC berechnen
pr_auc = auc(recall, precision)

print(f" PR-AUC: {pr_auc:.4f}")


# Sortiere Wahrscheinlichkeiten absteigend
sorted_indices = np.argsort(y_probs)[::-1]
sorted_true = y_test.iloc[sorted_indices].values

# Definiere Top-N-Stufen
step = 50
max_n = min(top_n, len(sorted_true))
top_n_values = np.arange(step, max_n + 1, step)

# Berechne Präzision in den Top-N
precision_at_n = [sorted_true[:n].sum() / n * 100 for n in top_n_values]

# Berechne erste Ableitung (Differenz der Precision)
precision_diff = np.diff(precision_at_n)

# Finde die stärkste negative Änderung (größter negativer Abfall)
min_delta_idx = np.argmin(precision_diff)
strong_drop_x = top_n_values[min_delta_idx + 1]  # +1 wegen np.diff()
strong_drop_y = precision_at_n[min_delta_idx + 1]

# mehrere starke Drops (z. B. Top 3 Drops)
top_k = 3
top_k_drops_idx = np.argsort(precision_diff)[:top_k]  # kleinste (negativste) Deltas
strong_drops = [(top_n_values[i + 1], precision_at_n[i + 1]) for i in top_k_drops_idx]

# Plot
plt.figure(figsize=(8, 5))
plt.plot(top_n_values, precision_at_n, marker='o', color='darkblue', label="Precision@N")


# Markiere stärksten Abfall
plt.scatter(strong_drop_x, strong_drop_y, color='red', zorder=5, label='Stärkster Abfall')
plt.annotate(f"↓ bei N={strong_drop_x}", (strong_drop_x, strong_drop_y),
             textcoords="offset points", xytext=(0, -15), ha='center', color='red')

# Markiere auch die Top-3 Drops
for x, y in strong_drops:
     plt.scatter(x, y, color='orange', zorder=5)
     plt.annotate(f"N={x}", (x, y), textcoords="offset points", xytext=(0, 10),
                  ha='center', fontsize=8, color='orange')
# Baseline zum Vergleich
baseline = y_test.mean() * 100
plt.axhline(baseline, color='gray', linestyle='--', label=f'Baseline: {baseline:.1f}%')

# Beschriftung & Layout
plt.xlabel("Top-N Vorhersagen (nach Score sortiert)")
plt.ylabel("Anteil der tatsächlichen 1en [%]")
plt.title("Präzision in den Top-N")
# plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
