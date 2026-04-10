# -*- coding: utf-8 -*-
"""
Analyse Machine Learning des trades depuis un fichier CSV.
Deux modèles sont entraînés : Régression logistique et Random Forest.
Les features utilisées sont : Actif, Sens, Volume, et durée du trade.

Usage : python ml_analysis.py
Le fichier CSV attendu est 'trades.csv' (généré par bot.py).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CSV_FILE = "trades.csv"


# ─────────────────────────────────────────────────────────────
# Chargement & préparation
# ─────────────────────────────────────────────────────────────

df = pd.read_csv(CSV_FILE)

df["win"]    = (pd.to_numeric(df["PnL"], errors="coerce") > 0).astype(int)
df["duree"]  = pd.to_numeric(df.get("Duration", df.get("Durée")), errors="coerce")
df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
df["Actif"]  = df["Actif"].astype(str)
df["Sens"]   = df["Sens"].astype(str)

df = df.dropna(subset=["Volume", "duree", "Actif", "Sens"])

print(f"Trades chargés : {len(df)}  |  Winrate global : {df['win'].mean() * 100:.1f}%")
print(df["win"].value_counts().rename({1: "Gain", 0: "Perte"}).to_string())


# ─────────────────────────────────────────────────────────────
# Modèle 1 & 2 — features catégorielles + Volume
# ─────────────────────────────────────────────────────────────

def build_pipeline(clf) -> Pipeline:
    """Construit un pipeline OneHotEncoder + classifieur."""
    preprocessor = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["Actif", "Sens"])],
        remainder="passthrough",
    )
    return Pipeline([("preprocess", preprocessor), ("clf", clf)])


X_cat = df[["Actif", "Sens", "Volume"]]
y     = df["win"]
X_train, X_test, y_train, y_test = train_test_split(X_cat, y, test_size=0.2, random_state=42)

for name, clf in [
    ("Régression logistique", LogisticRegression(max_iter=200)),
    ("Random Forest",         RandomForestClassifier(n_estimators=100, random_state=42)),
]:
    pipe = build_pipeline(clf)
    pipe.fit(X_train, y_train)
    print(f"\n{name} — précision : {pipe.score(X_test, y_test):.3f}")


# ─────────────────────────────────────────────────────────────
# Modèle 3 & 4 — Volume vs Durée avec frontière de décision
# ─────────────────────────────────────────────────────────────

X_num = df[["Volume", "duree"]]
X_train2, X_test2, y_train2, y_test2 = train_test_split(X_num, y, test_size=0.2, random_state=42)

models = [
    ("Régression logistique", LogisticRegression()),
    ("Random Forest",         RandomForestClassifier(n_estimators=100, random_state=42)),
]

plt.figure(figsize=(12, 5))

for i, (name, model) in enumerate(models, 1):
    model.fit(X_train2, y_train2)

    x_min, x_max = X_num["Volume"].min(), X_num["Volume"].max()
    y_min, y_max = X_num["duree"].min(),  X_num["duree"].max()
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    plt.subplot(1, 2, i)
    plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
    plt.scatter(X_test2["Volume"], X_test2["duree"],
                c=y_test2, cmap="coolwarm", edgecolor="k", s=40)
    plt.title(f"{name}\n(précision = {model.score(X_test2, y_test2):.2f})")
    plt.xlabel("Volume (lots)")
    plt.ylabel("Durée (min)")

plt.suptitle("Frontières de décision — Volume vs Durée", fontsize=13, y=1.02)
plt.tight_layout()
plt.show()
