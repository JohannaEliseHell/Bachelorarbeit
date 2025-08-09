import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.inspection import PartialDependenceDisplay
from catboost import CatBoostClassifier
from matplotlib import rcParams

# Konfiguration
RANDOM_SEED = 42  # Zufallsstartwert für Reproduzierbarkeit
COLOR_CYCLE = plt.rcParams['axes.prop_cycle'].by_key()['color']  
OUTPUT_DIR = '***'
os.makedirs(OUTPUT_DIR, exist_ok=True)  # Ausgabeverzeichnis erstellen, falls nicht vorhanden

# Schriftgrößen für Diagramme festlegen
label_fontsize = 18
tick_fontsize = 16
rcParams.update({
    'axes.labelsize': label_fontsize,
    'axes.titlesize': label_fontsize,
    'xtick.labelsize': tick_fontsize,
    'ytick.labelsize': tick_fontsize,
    'legend.fontsize': tick_fontsize
})

# Daten laden
df = pd.read_csv(
    '***',
    sep=';',
    decimal=',',
    encoding='latin1',
    low_memory=False
)

# Zielvariable und untersuchtes Merkmal für den PDP
TARGET = 'KZ_WIEDERANLAGE'
feature_1d = '+++'

# Zu analysierende Vorsorgetypen und deren Beschriftungen
vorsorge_typen = ['VERMOEGEN', 'ALTV_KLASSIK', 'ALTV_PERSP']
labels = ['Vermögensvertrag', 'Altersvorsorge Klassik', 'Altersvorsorge Perspektive']
label_map = dict(zip(vorsorge_typen, labels))

# Liste aller kategorischen Variablen im Datensatz
categorical_features_all = df.select_dtypes(include=['object', 'category']).columns.tolist()

# Gemeinsamen Plot vorbereiten
plt.figure(figsize=(10, 6))  # Plotfenster erstellen

for idx, typ in enumerate(vorsorge_typen):
    # Daten auf aktuellen Vorsorgetyp filtern
    df_sub = df[df['VORSORGETYP'] == typ].copy()

    # Falls zu wenige Beobachtungen vorhanden sind, dann überspringen
    if df_sub.shape[0] < 100:
        continue

    # Features und Zielvariable definieren
    X = df_sub.drop(columns=[TARGET])
    y = df_sub[TARGET]

    # Fehlende Werte behandeln:
    # Kategorische Variablen: 'missing'
    # Numerische Variablen: Medianwert
    categorical_features = [col for col in categorical_features_all if col in X.columns]
    for col in categorical_features:
        X[col] = X[col].fillna('missing')
    for col in X.select_dtypes(include=['float64', 'int64']).columns:
        X[col] = X[col].fillna(X[col].median())

    # Trainings- und Testdaten aufteilen (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=RANDOM_SEED
    )

    # CatBoost-Modell trainieren
    model = CatBoostClassifier(
        iterations=415,
        learning_rate=0.634,
        depth=5,
        l2_leaf_reg=7.1255,
        bagging_temperature=0.00579,
        cat_features=[f for f in categorical_features if f in X.columns],
        random_seed=RANDOM_SEED,
        verbose=0,
        early_stopping_rounds=50,
        eval_metric='AUC',
        auto_class_weights='Balanced'
    )
    model.fit(X_train, y_train, eval_set=(X_test, y_test), verbose=0)

    # Partiellen Abhängigkeitsplot (PDP) für das Merkmal berechnen
    fig, ax = plt.subplots()
    disp = PartialDependenceDisplay.from_estimator(
        model, X_test, [feature_1d], grid_resolution=100, ax=ax
    )
    plt.close(fig)  # Temporäre Figur schließen, da nur Daten übernommen werden

    # PDP-Daten extrahieren und in den gemeinsamen Plot einfügen
    line = disp.lines_[0][0]
    x_vals = line.get_xdata()
    y_vals = line.get_ydata()
    color = COLOR_CYCLE[idx % len(COLOR_CYCLE)]
    plt.plot(x_vals, y_vals, label=label_map[typ], color=color, linewidth=2)


# Plot finalisieren
plt.xlabel("***")
plt.xlim(15, 110)  # X-Achse auf plausiblen Bereich beschränken
plt.ylabel("Wiederanlagewahrscheinlichkeit")
plt.grid(True)
plt.legend()
plt.tight_layout()

# Plot speichern
output_path = os.path.join(OUTPUT_DIR, "***")
plt.savefig(output_path)
plt.show()
