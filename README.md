# 🌌 Dashboard d'Exploration et de Prédiction des Exoplanètes

Ce projet est une application interactive développée avec **Streamlit** permettant l'analyse exploratoire et la modélisation prédictive du jeu de données *Planets* (issu de Seaborn/NASA). L'objectif principal est de prédire la distance des exoplanètes en fonction de leurs caractéristiques physiques et orbitales.

## 🎯 Objectifs du Projet

L'application est conçue pour accompagner l'utilisateur à travers les étapes clés du Data Mining :
1.  **Analyse Exploratoire (EDA) :** Visualisation des méthodes de découverte, détection des valeurs aberrantes (outliers) et étude des corrélations.
2.  **Ingénierie des Données :** Nettoyage dynamique et gestion des valeurs manquantes via différentes stratégies d'imputation.
3.  **Machine Learning :** Entraînement d'un modèle de régression par Forêt Aléatoire (*Random Forest*) avec optimisation des hyperparamètres.
4.  **Déploiement :** Interface de prédiction en temps réel utilisant le modèle sauvegardé.

## 📂 Structure de l'Application (3 Pages)

L'application est organisée de manière modulaire :

*   **`main.py` (Accueil & Analyse) :** Présentation du projet, filtres globaux par année, et tableaux de bord d'analyse statistique avancée (Distributions, Corrélations, Qualité des données).
*   **`pages/page1.py` (Modélisation) :** Pipeline d'entraînement. Permet de configurer l'imputation, de régler les hyperparamètres du modèle et de sauvegarder le pipeline complet (`.joblib`).
*   **`pages/page2.py` (Prédiction & Interprétation) :** Interface de test du modèle. Elle charge le dernier modèle entraîné pour réaliser des prédictions sur de nouvelles données et affiche l'importance des variables (Feature Importance).

## 🛠️ Technologies Utilisées

*   **Langage :** Python 3.x
*   **Framework Web :** Streamlit
*   **Data Science :** Pandas, NumPy
*   **Visualisation :** Seaborn, Matplotlib
*   **Machine Learning :** Scikit-learn (RandomForestRegressor, SimpleImputer)
*   **Persistance :** Joblib

## 🚀 Installation et Lancement

1. **Cloner le projet :**
   ```bash
   git clone <url-du-repo>
   cd analyse
   ```

2. **Installer les dépendances :**
   ```bash
   pip install streamlit seaborn pandas scikit-learn joblib matplotlib
   ```

3. **Lancer l'application :**
   ```bash
   streamlit run main.py
   ```

## 📈 Méthodologie de Modélisation

Le dataset présentant une forte proportion de données manquantes (notamment sur la masse et la distance), le projet met l'accent sur :
*   **L'imputation statistique :** Utilisation de la médiane ou de la moyenne pour ne pas perdre l'information des autres variables.
*   **Évaluation robuste :** Utilisation du **RMSE** (Root Mean Squared Error) pour mesurer l'erreur en parsecs et du **R²** pour la variance expliquée.
*   **Interprétabilité :** Analyse de l'importance des caractéristiques pour comprendre quels facteurs (ex: période orbitale) influencent le plus la distance estimée.

---
*Projet réalisé dans le cadre du cours de Data Mining - Emmanuel Evilafo*