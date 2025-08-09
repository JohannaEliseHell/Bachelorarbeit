import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
import matplotlib as mpl

# Eingabe einer Excel-Zeilennummer. Diese Instanz soll erklärt werden
# Der Pandas-Index ist 0-basiert und es gibt eine Kopfzeile, daher wird der Wert um 2 reduziert
try:
    user_excel_row = int(input(" Excel-Zeilennummer: "))
except ValueError:
    print("Ungültige Eingabe")
    exit()

idx_to_explain = user_excel_row - 2  # Excel-Zeilennummer → Pandas-Index

# Daten laden
df = pd.read_csv(
    '***',
    sep=';', decimal=',', encoding='latin1'
)

if idx_to_explain not in df.index:
    print(f"Zeile {user_excel_row} existiert nicht im Datensatz.")
    exit()

instance_to_explain = df.loc[idx_to_explain].copy()
df = df.drop(index=idx_to_explain)

# Features und Zielvariable trennen
# Fehlwertebehandlung:
# Kategorische Merkmale - 'missing'
# Numerische Merkmale - Medianwert
X = df.drop(columns=['KZ_WIEDERANLAGE'])
y = df['KZ_WIEDERANLAGE']

cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

X[cat_cols] = X[cat_cols].fillna('missing')
X[num_cols] = X[num_cols].fillna(X[num_cols].median())

# Train-Test-Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# CatBoost-Modell trainieren (zuvor definierte Hyperparameter)
params = {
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
model = CatBoostClassifier(**params, cat_features=cat_cols)
model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)

# 5SHAP-Erklärung für die ausgewählte Instanz
# Berechnet die SHAP-Werte, wählt die wichtigsten Merkmale aus und erstellt einen Wasserfall-Plot
def explain_shap_instance():
    print(f"Erklärung für Excel-Zeile {user_excel_row} (Pandas-Index {idx_to_explain})")
    print("Originale Eingabedaten:")
    print(instance_to_explain)

    # Eingabedaten vorbereiten
    instance_df = pd.DataFrame([instance_to_explain.drop('KZ_WIEDERANLAGE')], columns=X.columns)
    instance_df[cat_cols] = instance_df[cat_cols].fillna('missing')
    instance_df[num_cols] = instance_df[num_cols].fillna(X[num_cols].median())

    # SHAP-Explainer initialisieren und Werte berechnen
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(instance_df)

    # Wichtigste Merkmale auswählen (Top 8 nach absolutem Beitrag)
    abs_vals = np.abs(shap_values.values[0])
    top_indices = np.argsort(abs_vals)[-8:][::-1]

    explanation_top8 = shap.Explanation(
        values=shap_values.values[0][top_indices],
        base_values=shap_values.base_values[0],
        data=shap_values.data[0][top_indices],
        feature_names=np.array(shap_values.feature_names)[top_indices]
    )

    # Wasserfall-Plot erstellen und speichern
    plt.figure()
    shap.plots.waterfall(explanation_top8, show=False)
    png_filename = f"***"
    plt.savefig(png_filename, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"PNG gespeichert: {png_filename}")

# Ausführung
explain_shap_instance()
