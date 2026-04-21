import streamlit as st
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
import joblib
import os

st.title("🤖 Modélisation")

df = sns.load_dataset("planets")

# Sélection des features
features_list = ['number', 'orbital_period', 'mass', 'year']
target = 'distance'

X = df[features_list]
y = df[target]

# Comme 'distance' est notre cible, on doit enlever les lignes où elle est nulle
mask = y.notna()
X = X[mask]
y = y[mask]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

st.subheader("1. Nettoyage & Imputation")
impute_strategy = st.selectbox("Stratégie d'imputation pour les valeurs manquantes", 
                                ["median", "mean", "most_frequent"])

st.subheader("2. Configuration des Hyperparamètres")
col1, col2, col3 = st.columns(3)
with col1:
    n_estimators = st.slider("Nombre d'estimateurs", 10, 500, 100)
    max_features = st.selectbox("Features par arbre", ["sqrt", "log2", None])
with col2:
    max_depth = st.slider("Profondeur max", 1, 50, 10)
    min_samples_leaf = st.slider("Min samples leaf", 1, 10, 1)
with col3:
    min_samples_split = st.slider("Min samples split", 2, 10, 2)
    bootstrap = st.checkbox("Bootstrap", value=True)

if st.button("Lancer l'entraînement"):
    # 1. Imputation avec la stratégie choisie
    imputer = SimpleImputer(strategy=impute_strategy)
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    
    # 2. Modèle
    model = RandomForestRegressor(
        n_estimators=n_estimators, 
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        bootstrap=bootstrap,
        random_state=42
    )
    model.fit(X_train_imputed, y_train)
    
    y_pred = model.predict(X_test_imputed)
    
    # 3. Métriques
    rmse = mean_squared_error(y_test, y_pred)**0.5
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("RMSE", f"{rmse:.2f}")
    m_col2.metric("MAE", f"{mae:.2f}")
    m_col3.metric("R² Score", f"{r2:.2f}")
    
    # 4. Sauvegarde (Modèle + Imputer + Features)
    joblib.dump(model, "model_planets.joblib")
    joblib.dump(imputer, "imputer_planets.joblib")
    joblib.dump(features_list, "features.joblib")
    st.success("Pipeline sauvegardé !")

st.divider()
st.subheader("💡 Guide des Hyperparamètres")
with st.expander("Comprendre l'utilité des réglages et leurs valeurs"):
    st.markdown("""
    L'ajustement de ces paramètres permet de trouver le meilleur équilibre entre un modèle trop simple (**underfitting**) et un modèle qui apprend les données par cœur (**overfitting**).

    *   **Nombre d'estimateurs (`n_estimators`)** : 
        *   *Utilité* : C'est le nombre d'arbres de décision dans la forêt. Plus il y en a, plus la prédiction est stable et robuste.
        *   *Valeurs* : Typiquement entre **100** et **500**. Au-delà, le temps de calcul augmente sans gain majeur de précision.
    *   **Features par arbre (`max_features`)** : 
        *   *Utilité* : Nombre de variables sélectionnées au hasard pour chaque division. Cela permet de "varier les points de vue" de chaque arbre.
        *   *Valeurs* : `sqrt` (racine carrée du total) est le standard. `None` utilise toutes les variables.
    *   **Profondeur max (`max_depth`)** : 
        *   *Utilité* : Limite la longueur maximale des branches. Trop élevé = le modèle apprend le "bruit" des données.
        *   *Valeurs* : **5 à 20** pour ce dataset.
    *   **Min samples leaf / split** : 
        *   *Utilité* : Contrôlent la taille minimale des groupes d'observations. Des valeurs plus hautes (ex: 5) forcent le modèle à généraliser.
    *   **Bootstrap** : 
        *   *Utilité* : Entraîne chaque arbre sur un échantillon aléatoire différent. C'est essentiel pour la robustesse du Random Forest.
    """)
    st.info("💡 **Conseil** : Pour les données exoplanétaires, une profondeur modérée (10-15) évite que le modèle ne devienne trop sensible aux valeurs aberrantes de distance.")