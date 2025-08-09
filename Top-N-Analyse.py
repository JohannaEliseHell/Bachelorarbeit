import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, roc_curve, auc
from catboost import CatBoostClassifier
import matplotlib.ticker as ticker
import os

# Schriftgröße festlegen
label_fontsize = 18
tick_fontsize = 15

# Ausgabeordner
save_dir = "***"
os.makedirs(save_dir, exist_ok=True)

# CSV-Datei laden
df = pd.read_csv('***',
                 sep=';',
                 decimal=',',
                 encoding='latin1')

X = df.drop(columns=['KZ_WIEDERANLAGE'])
y = df['KZ_WIEDERANLAGE']

# Kategorische und numerische Spalten behandeln
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
X[cat_cols] = X[cat_cols].fillna('missing')

num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
X[num_cols] = X[num_cols].fillna(X[num_cols].median())

# Trainings-/Testsplit
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Beste Hyperparameter
best_params = {
    'iterations': 415,
    'learning_rate': 0.634,
    'depth': 5,
    'l2_leaf_reg': 7.1255,
    'bagging_temperature': 0.00579,
    'random_seed': 42,
    'eval_metric': 'AUC',
    'auto_class_weights': 'Balanced',
    'verbose': 0
}

# Modelltraining
model = CatBoostClassifier(**best_params, cat_features=cat_cols)
model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)

# Vorhersagen extrahieren
y_probs = model.predict_proba(X_test)[:, 1]
optimal_threshold = 0.6987 # Vorherbestimmter Threshold
y_preds = (y_probs >= optimal_threshold).astype(int)

# Top-N-Analyse
total_ones = y_test.sum() # Gesamtanzahl der positiven Fälle (1-Klasse) im Testdatensatz
top_n = total_ones # Anzahl Top-N ist Anzahl der 1en im Testsatz
top_indices = np.argsort(y_probs)[::-1][:top_n] # Indizes der N höchsten vorhergesagten Wahrscheinlichkeiten (y_probs) ermitteln
top_n_true_ones = y_test.iloc[top_indices].sum() # Anzahl der tatsächlich positiven Fälle innerhalb dieser obersten N Vorhersagen

print(f" Gesamte 1en im Test: {int(total_ones)}")
print(f" 1en in Top {top_n:,}: {int(top_n_true_ones)} ({100 * top_n_true_ones/top_n:.2f} %)")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_probs)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f'Classifier (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('False Positive Rate', fontsize=label_fontsize)
plt.ylabel('True Positive Rate', fontsize=label_fontsize)
plt.xticks(fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.legend(loc='lower right', fontsize=12)
plt.tight_layout()
plt.savefig(f"{save_dir}/ROC_Curve.pdf")
plt.show()

# Precision-at-Top-N
precision, recall, _ = precision_recall_curve(y_test, y_probs)
pr_auc = auc(recall, precision)
print(f"🔹 PR-AUC: {pr_auc:.4f}")

# Precision@Top-N-Analyse
# Ziel: Überprüfung, wie hoch die Trefferquote (Precision) ist, wenn man nur die Top-N Vorhersagen nach Modellwahrscheinlichkeit betrachtet.

# Indizes der Vorhersagen in absteigender Reihenfolge der Wahrscheinlichkeit sortieren
sorted_indices = np.argsort(y_probs)[::-1]

# Wahre Klassenlabels in derselben Reihenfolge sortieren
sorted_true = y_test.iloc[sorted_indices].values

step = 50       # Schrittweite für die N-Werte
max_n = 3500    # Maximale Anzahl zu betrachtender Top-N-Fälle

# Liste der N-Werte 
top_n_values = np.arange(step, max_n + 1, step)

# Precision für jedes Top-N berechnen: Anteil der tatsächlich positiven Fälle in den ersten N Vorhersagen (in Prozent)
precision_at_n = [sorted_true[:n].sum() / n * 100 for n in top_n_values]

# Baseline-Wert (Anteil positiver Fälle im gesamten Testdatensatz)
baseline = y_test.mean() * 100

plt.figure(figsize=(8, 5))

# Trefferquote in den Top-N als Kurve darstellen
plt.plot(top_n_values, precision_at_n, marker='o', color='darkblue',
         label="Trefferquote in den Top-N")

# Baseline als gestrichelte horizontale Linie einzeichnen
plt.axhline(baseline, color='gray', linestyle='--',
            label=f'Baseline: {baseline:.1f} %')

# Achsenbeschriftungen und Formatierung
plt.xlabel("Top-N Vorhersagen nach Wahrscheinlichkeit sortiert", fontsize=label_fontsize)
plt.ylabel("Anteil der 1en in Prozent", fontsize=label_fontsize)
plt.xticks(fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.xlim(0, 3500)
plt.ylim(0, 80)  # Y-Achse auf einen sinnvollen Bereich begrenzen

# X-Achse im deutschen Format (Tausenderpunkt statt -komma)
plt.gca().xaxis.set_major_formatter(
    ticker.FuncFormatter(lambda x, _: f'{int(x):,}'.replace(',', '.'))
)

# Gitternetz, Legende und Layout
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper right', fontsize=12)
plt.tight_layout()

# Plot speichern und anzeigen
plt.savefig(f"***")
plt.show()
