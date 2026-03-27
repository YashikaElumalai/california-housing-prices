import streamlit as st
import numpy as np
from model import train_model

# Load model
model, scaler, feature_names = train_model()

st.title("🏠 House Price Prediction (Ridge Regression)")

st.write("Enter housing details:")

# User Inputs
inputs = []
for feature in feature_names:
    value = st.number_input(f"{feature}", value=0.0)
    inputs.append(value)

# Prediction Button
if st.button("Predict Price"):
    input_array = np.array(inputs).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)

    st.success(f"Predicted House Price: ${prediction[0]*100000:.2f}")
