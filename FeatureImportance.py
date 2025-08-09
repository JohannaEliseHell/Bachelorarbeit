import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split


# Konfiguration
RANDOM_SEED = 42
TRAIN_RATIO = 0.8


# Daten einlesen und Vorverarbeitung
df = pd.read_csv('***',
                 sep=';', decimal=',', encoding='latin1')

X = df.drop(columns=['KZ_WIEDERANLAGE'])
y = df['KZ_WIEDERANLAGE']
# Schriftgröße festlegen
label_fontsize = 18
tick_fontsize = 16


# Fehlende Werte behandeln
categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

for col in categorical_features:
    X[col] = X[col].fillna('missing')

for col in X.select_dtypes(include=['float64', 'int64']).columns:
    X[col] = X[col].fillna(X[col].median())


# Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=(1 - TRAIN_RATIO), random_state=RANDOM_SEED
)

# Cat-Boost-Modell trainieren mit ausgewählten Parametern
model = CatBoostClassifier(
    iterations=415,
    learning_rate=0.634,
    depth=5,
    l2_leaf_reg=7.1255,
    bagging_temperature=0.00579,
    cat_features=[col for col in categorical_features if col in X.columns],
    random_seed=RANDOM_SEED,
    verbose=0,
    early_stopping_rounds=50,
    eval_metric='AUC',
    auto_class_weights='Balanced'
)

model.fit(X_train, y_train, eval_set=(X_test, y_test))

# Feature Importance berechnen
importances = model.get_feature_importance()
features = X.columns

# DataFrame zur Anzeige
feature_importance_df = pd.DataFrame({
    'Merkmal': features,
    'Wichtigkeit': importances
}).sort_values(by='Wichtigkeit', ascending=False)

print("\n Top 8 Merkmale nach Wichtigkeit:")
print(feature_importance_df.head(8))



# Mapping für deutsche Achsentitel
feature_label_map = {
    '***': '***',
}

# Plot der wichtigsten 8 Merkmale
top_n = 8
top_features_df = feature_importance_df.head(top_n).copy()

# Labels ersetzen
top_features_df['Merkmal_deutsch'] = top_features_df['Merkmal'].map(feature_label_map)

plt.figure(figsize=(8, 6))
plt.barh(
    top_features_df['Merkmal_deutsch'][::-1],
    top_features_df['Wichtigkeit'][::-1],
    color='tab:blue'
)

plt.xlabel("Feature Importance", fontsize=label_fontsize)
plt.xticks(fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)
plt.tight_layout()

# Speichern als PDF
plt.savefig("***")
plt.show()
