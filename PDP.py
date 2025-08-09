import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.model_selection import train_test_split
from sklearn.inspection import PartialDependenceDisplay
from catboost import CatBoostClassifier

from sklearn.utils import resample
from sklearn.inspection import PartialDependenceDisplay


RANDOM_SEED = 42 # Fester Zufallswert für Reproduzierbarkeit

# Schriftgröße im Plot festlegen
label_fontsize = 18
tick_fontsize = 16

mpl.rcParams.update({
    'axes.labelsize': label_fontsize,
    'xtick.labelsize': tick_fontsize,
    'ytick.labelsize': tick_fontsize,
    'legend.fontsize': tick_fontsize,
    'axes.titlesize': label_fontsize
})

# Daten einlesen
df = pd.read_csv(
    '***',
    sep=';',
    decimal=',',
    encoding='latin1'
)

X = df.drop(columns=['KZ_WIEDERANLAGE'])  # Merkmalsmatrix (alle Spalten außer Zielvariable)
y = df['KZ_WIEDERANLAGE']                 # Zielvariable

categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist() #kategorische Merkmale bestimmen

for col in categorical_features:
    X[col] = X[col].fillna('missing') # fehlende Werte mit 'missing' auffüllen

for col in X.select_dtypes(include=['float64', 'int64']).columns:
    X[col] = X[col].fillna(X[col].median()) # fehlende numerische Werte mit dem Median auffüllen


# Daten in Trainings- und Testdaten splitten (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=RANDOM_SEED
)

# CatBoost-Modell trainieren (mit durch Optuna-Training bestimmten Parametern)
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
model.fit(X_train, y_train, eval_set=(X_test, y_test), verbose=0) # Modelltraining mit Early Stopping auf dem Testdatensatz (eval_set)

# 1D PDP für Vertragslaufzeit
fig, ax = plt.subplots(figsize=(8, 6)) #Erstellung einer Figure
# Erzeugung des PDPs
PartialDependenceDisplay.from_estimator(
    model, # trainiertes Vorhersagemodell
    X_test, # Datensatz, auf dem die PDP-Werte geschätzt werden
    features=['***'], # zu untersuchendes Merkmal 
    grid_resolution=20, # Anzahl der Ausprägungen, an denen der PDP berechnet wird
    ax=ax # Achsenobjekt, auf dem der Plot gezeichnet wird
)

# Achsentitel setzen
ax.set_xlabel("***") 
ax.set_ylabel("Mittlere Modellvorhersage")

# Speichern & Anzeigen
plt.tight_layout()
#plt.savefig("***")
plt.show()

# 2D PDP erstellen für Vertragslaufzeit und Alter bei Vertragsablauf
# Funktion wie oben, aber 2-D Plot, weil "features" ein Tupel mit zwei Merkmalen
fig, ax = plt.subplots(figsize=(8, 6))
# Erstellung des 2D-Plots
disp = PartialDependenceDisplay.from_estimator(
    model,
    X_test,
    features=[('***', '***')], # Tupel mit zwei Merkmalen für die kombinierte Analyse
    grid_resolution=10,
    ax=ax
)

ax = disp.axes_[0, 0] # Zugriff auf das Achsenobjekt des Plots (bei 2D-PDP in disp.axes_[0, 0] gespeichert)
ax.set_ylabel("***")

# Speichern & Anzeigen
plt.tight_layout()
plt.savefig("***")
plt.show()

