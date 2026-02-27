# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import folium
from streamlit_folium import st_folium

# Load Model
model = joblib.load("model/tree_health_model.pkl")
scaler = joblib.load("model/scaler.pkl")
label_encoders = joblib.load("model/label_encoders.pkl")

st.set_page_config(page_title="Urban Tree Health - Pune", layout="wide")

st.title("🌳 Urban Tree Health & Survival Prediction")
st.markdown("### Smart City & Sustainable Environment Initiative")

# Sidebar Input
st.sidebar.header("Enter Tree Details")

girth = st.sidebar.number_input("Girth (cm)", 1.0)
height = st.sidebar.number_input("Height (m)", 1.0)
canopy = st.sidebar.number_input("Canopy Diameter (m)", 1.0)

if st.sidebar.button("Predict Tree Health"):
    
    growth_ratio = height / girth
    canopy_density = canopy / height
    vitality_score = (canopy * girth) / height
    
    input_data = np.array([[girth, height, canopy,
                            0,0,0,0,0,
                            growth_ratio,
                            canopy_density,
                            vitality_score]])
    
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    
    condition = label_encoders["condition"].inverse_transform(prediction)[0]
    
    if condition.lower() == "good":
        st.success(f"Tree Health: {condition}")
    else:
        st.error(f"Tree Health: {condition}")

# Map Section
st.header("🌍 Pune Tree Health Map")

pune_map = folium.Map(location=[18.5204, 73.8567], zoom_start=11)
st_folium(pune_map, width=1000, height=500)

st.markdown("---")
st.markdown("### Sustainability Impact")
st.write("Supports urban climate resilience and smart infrastructure planning.")