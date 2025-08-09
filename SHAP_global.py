import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
import os

# Konfiguration
RANDOM_SEED = 42
TRAIN_RATIO = 0.8
COLOR_DARK = '#0050A0'
# Schriftgrößen
label_fontsize = 18
tick_fontsize = 16

# Speicherort festlegen
save_dir = "***"
os.makedirs(save_dir, exist_ok=True)


# Daten laden einlesen
df = pd.read_csv('***',
                 sep=';', decimal=',', encoding='latin1')

X = df.drop(columns=['KZ_WIEDERANLAGE'])
y = df['KZ_WIEDERANLAGE']

# Fehlende Werte behandeln
categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
for col in categorical_features:
    X[col] = X[col].fillna('missing')

for col in X.select_dtypes(include=['float64', 'int64']).columns:
    X[col] = X[col].fillna(X[col].median())


# One-Hot-Encoding
X_encoded = pd.get_dummies(X, drop_first=False)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, stratify=y, test_size=(1 - TRAIN_RATIO), random_state=RANDOM_SEED
)

# CatBoost Modell trainieren
model = CatBoostClassifier(
    iterations=415,
    learning_rate=0.634,
    depth=5,
    l2_leaf_reg=7.1255,
    bagging_temperature=0.00579,
    random_seed=RANDOM_SEED,
    verbose=0,
    early_stopping_rounds=50,
    eval_metric='AUC',
    auto_class_weights='Balanced'
)
model.fit(X_train, y_train, eval_set=(X_test, y_test))

# SHAP-Werte berechnen
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# SHAP Summary Plot 

# Liste der Variablen, die betrachtet werden sollen
variablen = ['***'
]
# Indexpositionen dieser Variablen im X_test-DataFrame ermitteln
indices = [X_test.columns.get_loc(col) for col in variablen]
# SHAP-Werte auf die gewählten numerischen Merkmale filtern
# (Zeilen = Beobachtungen, Spalten = nur die ausgewählten Features)
shap_values_filtered_num = shap_values[:, indices]
# Gleiche Filterung der Eingabedaten (nur ausgewählte Features behalten)
X_test_filtered_num = X_test[variablen]

# Labels
feature_labels = {
    '***'
}

# Plot
plt.figure(figsize=(8, 6))
shap.summary_plot(
    shap_values_filtered_num,
    X_test_filtered_num.rename(columns=feature_labels),
    feature_names=[feature_labels[col] for col in variablen],
    show=False
)

plt.xlabel("SHAP Werte (Einfluss auf Modelausgabe)")

# Farbskala auf Deutsch
cbar = plt.gcf().axes[-1]
ticks = cbar.get_yticks()
if len(ticks) >= 2:
    cbar.set_yticklabels(["Niedrig"] + [""] * (len(ticks) - 2) + ["Hoch"])
cbar.set_ylabel("Merkmalswert")

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "***")) 
plt.show()
