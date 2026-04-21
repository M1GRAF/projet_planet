import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="Analyse Planets", layout="wide")

st.title("🌌 Projet Data Mining : Exploration & Prédiction des Exoplanètes")

st.info("💡 **Contexte :** Ce projet utilise le célèbre dataset 'Planets' de la bibliothèque Seaborn, regroupant des données sur les exoplanètes découvertes par la NASA jusqu'en 2014.")

col_desc1, col_desc2 = st.columns(2)

with col_desc1:
    st.subheader("🎯 Objectifs du Projet")
    st.markdown("""
    1.  **Exploration Interactive (EDA)** : Analyser les méthodes de découverte et les relations entre les caractéristiques physiques des planètes.
    2.  **Gestion de la Qualité** : Traiter les valeurs manquantes et identifier les valeurs aberrantes (outliers) pour assainir les données.
    3.  **Modélisation Prédictive** : Construire un modèle de **Random Forest Regression** pour estimer la distance d'une planète en fonction de son profil.
    4.  **Déploiement** : Offrir une interface permettant de tester le modèle en temps réel.
    """)

with col_desc2:
    st.subheader("📋 Méthodologie")
    st.markdown("""
    *   **Prétraitement** : Imputation statistique (Moyenne/Médiane) pour combler les lacunes massives du dataset.
    *   **Algorithme** : Forêt Aléatoire pour sa capacité à gérer les relations non-linéaires.
    *   **Évaluation** : Utilisation du RMSE (Erreur Quadratique Moyenne) et du coefficient R² pour valider la précision.
    """)

@st.cache_data
def load_data():
    return sns.load_dataset("planets")

df = load_data()

# --- Barre latérale pour le Nettoyage et les Filtres ---
st.sidebar.header("⚙️ Configuration des données")

# 1. Filtre par année
year_range = st.sidebar.slider(
    "Sélectionnez la période (Années)",
    int(df['year'].min()),
    int(df['year'].max()),
    (int(df['year'].min()), int(df['year'].max()))
)

# 2. Options de nettoyage
st.sidebar.subheader("Nettoyage")
cleaning_method = st.sidebar.radio(
    "Traitement des valeurs manquantes :",
    ["Conserver telles quelles", "Supprimer les lignes (dropna)", "Imputer les valeurs"]
)

if cleaning_method == "Imputer les valeurs":
    strategy = st.sidebar.selectbox("Stratégie d'imputation", ["mean", "median", "most_frequent"])

# --- Application des filtres et du nettoyage ---
df_filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])].copy()

if cleaning_method == "Supprimer les lignes (dropna)":
    df_filtered = df_filtered.dropna()
elif cleaning_method == "Imputer les valeurs":
    # Imputation des colonnes numériques uniquement pour l'EDA
    numeric_cols = df_filtered.select_dtypes(include=[np.number]).columns
    imputer = SimpleImputer(strategy=strategy)
    df_filtered[numeric_cols] = imputer.fit_transform(df_filtered[numeric_cols])

# --- Affichage des résultats ---
st.subheader("1. Aperçu des données")
col_stat1, col_stat2 = st.columns([1, 2])
with col_stat1:
    st.write(f"Dimensions actuelles : **{df_filtered.shape[0]}** lignes, **{df_filtered.shape[1]}** colonnes")
    st.write("Valeurs manquantes restantes :")
    st.write(df_filtered.isnull().sum())
with col_stat2:
    st.write("Statistiques descriptives :")
    st.dataframe(df_filtered.describe())

st.subheader("2. Analyse Exploratoire (EDA)")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Distributions", "Corrélations", "Analyse Temporelle", "Qualité des Données", "Relations Globales"])

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("Méthodes de découverte")
        fig, ax = plt.subplots()
        # Utilisation de df_filtered pour que le graphique soit dynamique
        sns.countplot(y="method", data=df_filtered, order=df_filtered['method'].value_counts().index, palette="viridis", hue="method", legend=False, ax=ax)
        st.pyplot(fig)
    with col_b:
        st.write("Distribution de la Distance (log)")
        fig, ax = plt.subplots()
        sns.histplot(df_filtered["distance"].dropna(), kde=True, color="skyblue", ax=ax)
        ax.set_xscale('log')
        st.pyplot(fig)

    st.markdown("---")
    st.write("🔍 **Détection des Outliers (Méthode IQR)**")

    # Calcul des statistiques d'outliers pour les colonnes numériques
    numeric_cols = df_filtered.select_dtypes(include=[np.number]).columns
    outlier_stats = []

    for col in numeric_cols:
        q1 = df_filtered[col].quantile(0.25)
        q3 = df_filtered[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        # Comptage des lignes hors bornes
        outlier_count = df_filtered[(df_filtered[col] < lower_bound) | (df_filtered[col] > upper_bound)].shape[0]
        outlier_stats.append({
            "Variable": col,
            "Nombre d'outliers": outlier_count,
            "Pourcentage (%)": round((outlier_count / len(df_filtered)) * 100, 2),
            "Borne Inf (Q1 - 1.5*IQR)": round(lower_bound, 2),
            "Borne Sup (Q3 + 1.5*IQR)": round(upper_bound, 2)
        })

    st.dataframe(pd.DataFrame(outlier_stats), use_container_width=True, hide_index=True)

    # Visualisation par Boxplot pour confirmer les statistiques
    fig_box, ax_box = plt.subplots(figsize=(10, 4))
    sns.boxplot(data=df_filtered[numeric_cols], orient="h", palette="Set2", ax=ax_box)
    ax_box.set_xscale('log')
    ax_box.set_title("Distribution et Outliers (Échelle Log)")
    st.pyplot(fig_box)

with tab2:
    st.write("Matrice de Corrélation")
    fig, ax = plt.subplots()
    numeric_df = df_filtered.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)

with tab3:
    st.write("Évolution des découvertes par année")
    fig, ax = plt.subplots()
    sns.histplot(df_filtered["year"], bins=max(1, year_range[1]-year_range[0]), kde=True, color="orange", ax=ax)
    st.pyplot(fig)

with tab4:
    st.write("Visualisation des Valeurs Manquantes")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(df_filtered.isnull(), yticklabels=False, cbar=False, cmap='viridis', ax=ax)
    st.pyplot(fig)
    st.caption("Les lignes jaunes indiquent les données manquantes dans le jeu de données filtré.")

with tab5:
    st.write("Relations Globales (Pairplot)")
    if df_filtered.dropna().shape[0] > 1:
        df_clean = df_filtered.dropna()
        fig = sns.pairplot(df_clean.sample(min(200, len(df_clean))), hue='method', palette='husl')
        st.pyplot(fig)
    else:
        st.warning("Pas assez de données complètes pour afficher le Pairplot avec ces filtres.")