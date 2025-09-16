import streamlit as st
import pandas as pd
import pickle
import numpy as np

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Smart Irrigation Predictor",
    page_icon="🌱",
    layout="centered"
)


# --- LOAD SAVED MODEL AND SCALER ---
# Use st.cache_resource to load the model and scaler only once
@st.cache_resource
def load_artifacts():
    """Loads the saved model and scaler from pickle files."""
    with open("models/random_forest_model.pkl", "rb") as f_model:
        model = pickle.load(f_model)
    with open("models/scaler.pkl", "rb") as f_scaler:
        scaler = pickle.load(f_scaler)
    return model, scaler

model, scaler = load_artifacts()


# --- APP LAYOUT ---
st.title("🌱 Smart Irrigation Model Tester")
st.markdown(
    """
    This app predicts whether you should water your plants based on sensor data.
    Adjust the sliders in the sidebar to match the current conditions.
    """
)

# --- SIDEBAR FOR USER INPUT ---
st.sidebar.header("Enter Sensor Readings")

# Function to get user inputs from sliders
def get_user_inputs():
    """Creates sliders in the sidebar and returns a DataFrame with the inputs."""
    soil_ec = st.sidebar.slider("Soil EC (dS/m)", min_value=0.0, max_value=5.0, value=1.8, step=0.1)
    soil_moisture = st.sidebar.slider("Soil Moisture (%)", min_value=0, max_value=100, value=40)
    temperature = st.sidebar.slider("Temperature (°C)", min_value=0, max_value=50, value=27)
    humidity = st.sidebar.slider("Humidity (%)", min_value=0, max_value=100, value=65)

    # Create a dictionary for the inputs
    data = {
        'soil_ec': soil_ec,
        'soil_moisture': soil_moisture,
        'temperature': temperature,
        'humidity': humidity
    }
    
    # Convert dictionary to a DataFrame
    features = pd.DataFrame(data, index=[0])
    return features

# Get inputs
input_df = get_user_inputs()

# --- MAIN PANEL FOR DISPLAYING RESULTS ---
st.header("Current Sensor Readings")
st.write(input_df)

# Prediction button
if st.button("Predict Action", type="primary"):
    # --- SCALING AND PREDICTION ---
    # 1. Scale the user input using the loaded scaler
    scaled_input = scaler.transform(input_df)

    # 2. Make a prediction using the loaded model
    prediction = model.predict(scaled_input)
    prediction_proba = model.predict_proba(scaled_input)

    # --- DISPLAY PREDICTION ---
    st.header("Prediction Result")
    
    # Display human-readable result
    if prediction[0] == 1:
        st.success("✅ Recommendation: Time to Water!", icon="💧")
    else:
        st.warning("❌ Recommendation: Do Not Water.", icon="☀️")

    # Display prediction confidence
    st.subheader("Prediction Confidence")
    confidence_df = pd.DataFrame({
        'Action': ["Don't Water", "Water"],
        'Probability': prediction_proba[0]
    })
    st.dataframe(confidence_df.style.format({'Probability': "{:.2%}"}), use_container_width=True)