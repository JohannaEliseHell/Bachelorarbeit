import pandas as pd
import numpy as np
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import matplotlib as mpl

from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


# Eingabe einer Excel-Zeilennummer. Diese Instanz soll erklärt werden
# Der Pandas-Index ist 0-basiert und es gibt eine Kopfzeile, daher wird der Wert um 2 reduziert
try:
    user_excel_row = int(input("Excel-Zeilennummer: "))
except ValueError:
    print(" Ungültige Eingabe")
    exit()

idx_to_explain = user_excel_row - 2  # Excel-Zeilennummer → Pandas-Index

# Schriftgrößen definieren
label_fontsize = 18
tick_fontsize = 16

mpl.rcParams.update({
    'axes.labelsize': label_fontsize,
    'axes.titlesize': label_fontsize,
    'xtick.labelsize': tick_fontsize,
    'ytick.labelsize': tick_fontsize,
    'legend.fontsize': tick_fontsize
})

# Label-Mapping
feature_mapping = {
    '***': '***',
}

# Werte-Mappings für schönere Text-Ausgaben
value_map = {
    "***": {
        "***": "***",
    }
}


# Daten einlesen
df = pd.read_csv('***',
                 sep=';', decimal=',', encoding='latin1')

# Prüfen, ob die gewünschte Zeile existiert
if idx_to_explain not in df.index:
    print(f" Zeile {user_excel_row} existiert nicht im Datensatz.")
    exit()

# Instanz, die erklärt werden soll, aus dem Trainingsdatensatz entfernen
instance_to_explain = df.loc[idx_to_explain].copy()
df = df.drop(index=idx_to_explain)

# Daten vorverarbeiten
X = df.drop(columns=['KZ_WIEDERANLAGE'])
y = df['KZ_WIEDERANLAGE']

cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

X[cat_cols] = X[cat_cols].fillna('missing')
X[num_cols] = X[num_cols].fillna(X[num_cols].median())

# Cat-Boost-Modell (wie bei PDP)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

catboost_model = CatBoostClassifier(
    iterations=415,
    learning_rate=0.634,
    depth=5,
    l2_leaf_reg=7.1255,
    bagging_temperature=0.00579,
    random_seed=42,
    eval_metric='AUC',
    auto_class_weights='Balanced',
    verbose=0,
    cat_features=cat_cols
)
catboost_model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)

# One-Hot-Encoding
X_encoded = pd.get_dummies(X, drop_first=True)
X_train_enc, X_test_enc, y_train_enc, y_test_enc = train_test_split(
    X_encoded, y, test_size=0.2, stratify=y, random_state=42)

# Einfaches, robustes Modell für LIME (hier RandomForest)
lime_model = RandomForestClassifier(n_estimators=100, random_state=42)
lime_model.fit(X_train_enc, y_train_enc)


# LIME-Erklärung mit gemappten Labels (Erklärt die zuvor gewählte Instanz mit LIME und speichert Plot)
def explain_lime_instance():
    print(f"\n LIME-Erklärung für Excel-Zeile {user_excel_row} (Pandas-Index {idx_to_explain})")

    # Lesbare Ausgabe der Instanz (mit Wert-Mappings)
    instance_mapped = instance_to_explain.copy()
    for col, mapping in value_map.items():
        if col in instance_mapped and pd.notnull(instance_mapped[col]):
            instance_mapped[col] = mapping.get(instance_mapped[col], instance_mapped[col])
    print(" Originale Eingabedaten:")
    print(instance_mapped)

    # Die zu erklärende Beobachtung als DataFrame (ohne Zielvariable) vorbereiten
    instance_df = pd.DataFrame([instance_to_explain.drop('KZ_WIEDERANLAGE')], columns=X.columns)
    # Gleiche Fehlwertbehandlung wie im Training
    instance_df[cat_cols] = instance_df[cat_cols].fillna('missing')
    instance_df[num_cols] = instance_df[num_cols].fillna(X[num_cols].median())

    # One-Hot-Encoding der Instanz und fehlende Dummy-Spalten ergänzen
    instance_encoded = pd.get_dummies(instance_df, drop_first=False)
    missing_cols = set(X_encoded.columns) - set(instance_encoded.columns)
    for col in missing_cols:
        instance_encoded[col] = 0
    # Spaltenreihenfolge exakt wie im Trainings-ONE-Hot-Encoding
    instance_encoded = instance_encoded[X_encoded.columns]

    # LIME-Tabular-Explainer auf Basis der One-Hot-Encoded-Daten
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_encoded.values,
        feature_names=X_encoded.columns.tolist(),
        class_names=['Nicht_Wiederanlage', 'Wiederanlage'],
        mode='classification'
    )

    # Lokale Erklärung dieser Instanz (Top 8 Beiträge)
    exp = explainer.explain_instance(
        data_row=instance_encoded.values[0],
        predict_fn=lambda x: lime_model.predict_proba(pd.DataFrame(x, columns=X_encoded.columns)),
        num_features=8
    )

    # Standard-LIME-Plot erzeugen
    fig = exp.as_pyplot_figure()
    plt.title("")  # kein Titel
    ax = plt.gca()
    yticks = ax.get_yticklabels() # y-Achsen-Beschriftung
    new_labels = []

    for tick in yticks:
        full_label = tick.get_text()
        parts = full_label.split()
        varname = parts[0].split('=')[0].strip()
        comparison = full_label[len(varname):].strip()

        mapped_label = feature_mapping.get(varname, varname) #Mapping anwenden
        new_label = f"{mapped_label} {comparison}"
        new_labels.append(new_label)

    ax.set_yticklabels(new_labels) # neue Labels setzen
    plt.tight_layout()

    #Ergebnisse speichern
    pdf_path = f"***"
    plt.savefig(pdf_path, bbox_inches='tight')

    plt.show()

# Ausführen
explain_lime_instance()
