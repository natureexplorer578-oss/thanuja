import streamlit as st
import numpy as np
import joblib

# Load saved model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Medical Cost Prediction", layout="centered")

st.title("🏥 Medical Cost Prediction App")
st.write("Predict medical insurance cost using Machine Learning")

st.divider()

# Input fields
age = st.number_input("Age", min_value=18, max_value=100, value=25)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=25.0)
children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])

st.divider()

if st.button("Predict Medical Cost"):

    # Encoding manually (MUST match training encoding)
    sex = 1 if sex == "male" else 0
    smoker = 1 if smoker == "yes" else 0
    
    region_mapping = {
        "southwest": 0,
        "southeast": 1,
        "northwest": 2,
        "northeast": 3
    }
    
    region = region_mapping[region]

    # Create input array
    input_data = np.array([[age, sex, bmi, children, smoker, region]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    st.success(f"💰 Estimated Medical Cost: ${prediction[0]:,.2f}")
    