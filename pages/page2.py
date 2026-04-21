import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os

st.title("📈 Interprétation & Prédiction")

model_path = "model_planets.joblib"

if os.path.exists(model_path):
    model = joblib.load(model_path)
    imputer = joblib.load("imputer_planets.joblib")
    features = joblib.load("features.joblib")
    
    st.subheader("Faire une prédiction")
    st.write("Entrez les caractéristiques de l'exoplanète :")
    
    col1, col2 = st.columns(2)
    with col1:
        number = st.number_input("Number", value=1)
        orbital_period = st.number_input("Orbital Period", value=300.0)
    with col2:
        mass = st.number_input("Mass", value=1.0)
        year = st.number_input("Year", value=2010)

    input_data = pd.DataFrame([[number, orbital_period, mass, year]], columns=features)
    
    if st.button("Prédire la distance"):
        # Appliquer l'imputation sur l'entrée (même si remplie ici, c'est une bonne pratique)
        input_imputed = imputer.transform(input_data)
        prediction = model.predict(input_imputed)
        st.success(f"La distance estimée est de : {prediction[0]:.2f} parsecs")
        
    st.divider()
    st.subheader("Interprétation")
    st.write("Importance des variables :")
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    importances = model.feature_importances_
    fig, ax = plt.subplots()
    sns.barplot(x=importances, y=features, ax=ax)
    st.pyplot(fig)
else:
    st.warning("Veuillez d'abord entraîner le modèle sur la Page 1.")