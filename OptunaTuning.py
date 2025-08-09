import pandas as pd                     
import numpy as np                       
import time                              
import optuna                            
import matplotlib.pyplot as plt          
import seaborn as sns                   

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from catboost import CatBoostClassifier 

# Daten einlesen
df = pd.read_csv(r'***', 
                 sep=';', decimal=',', header=0) #Einlesen des Datensatzes

X = df.drop(columns=['KZ_WIEDERANLAGE'])  # Merkmalsmatrix (alle Spalten außer Zielvariable)
y = df['KZ_WIEDERANLAGE']                 # Zielvariable

categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist() #Kategorische Merkmale identifizieren

# Fehlende Werte behandeln
# Kategorische Merkmale: fehlende Werte durch 'missing' ersetzen
for col in categorical_features:
    X[col] = X[col].fillna('missing')

# Numerische Merkmale: fehlende Werte durch Median ersetzen
for col in X.select_dtypes(include=['float64', 'int64']).columns:
    X[col] = X[col].fillna(X[col].median())

# Aufteilung in Trainings- und Testdaten (80/20 ist beste Kombination)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)


# Erste Modellierung zur Ermittlung der wichtigsten Merkmale
model = CatBoostClassifier(iterations=300, cat_features=categorical_features, 
                           verbose=0, random_seed=42)
model.fit(X_train_full, y_train_full)

# Wichtigkeit der Merkmale extrahieren
importances = pd.DataFrame({
    'feature': X_train_full.columns,
    'importance': model.get_feature_importance()
}).sort_values(by='importance', ascending=False)

# Top 20 wichtigste Merkmale auswählen
top_features = importances.head(20)['feature'].tolist()

# Trainings- und Testdaten auf Top-Features reduzieren für bessere Übersichtlichkeit
X_train = X_train_full[top_features]
X_test = X_test[top_features]

# Optuna-Ziel-Funktion zur Hyperparameteroptimierung (Intervalle der Parameter vorher gewählt, um die Laufzeit zu reduzieren)
def objective(trial):
    params = {
        "iterations": trial.suggest_int("iterations", 300, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 2),
        "border_count": trial.suggest_int("border_count", 32, 128),
        "random_strength": trial.suggest_float("random_strength", 1, 10),
        "cat_features": [f for f in categorical_features if f in top_features],
        "verbose": 0,
        "random_seed": 42,
        "thread_count": -1  
    }
    # Cross-Validation zur Bewertung
    model = CatBoostClassifier(**params) # Erstellt ein CatBoost-Modell mit aktuellen Parametern aus dem Optuna-Trial
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    score = cross_val_score(model, X_train, y_train_full, cv=cv, 
                            scoring='accuracy', n_jobs=-1).mean()
    return score


# Hyperparameter-Optimierung starte
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=25, show_progress_bar=True)

print("Beste Parameterkombination:")
print(study.best_params)

# Finales Modell trainieren mit Early Stopping
final_model = CatBoostClassifier(
    **study.best_params,
    early_stopping_rounds=50,      # Stoppt Training frühzeitig nach 50 Iterationen ohne Fortschritt
    eval_metric='Accuracy'         # Evaluierungsmetrik
)

# Training mit Validierungsdaten zur Steuerung von Early Stopping
final_model.fit(
    X_train,
    y_train_full,
    eval_set=(X_test, y_test),
    verbose=100
)

# Visualisierung der wichtigsten Merkmale (Top 10)
plt.figure(figsize=(10, 6))
feat_imp = final_model.get_feature_importance(prettified=True)
sns.barplot(data=feat_imp.head(10), x='Importances', y='Feature Id')
plt.title("Top 10 Feature Importances")
plt.tight_layout()
plt.show()

# Modellgüte auf Testdaten ausgeben 
test_acc = final_model.score(X_test, y_test)
print(f"\n Test Accuracy: {test_acc:.4f}")
