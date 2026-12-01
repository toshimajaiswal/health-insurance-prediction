from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocess import preprocess_dataframe

MODEL_PATH = Path(__file__).resolve().parent / "model" / "health_insurance_model.pkl"

# --------------------------------
# Streamlit UI (set_page_config must be the first Streamlit call)
# --------------------------------
st.set_page_config(page_title="Health Insurance Prediction", layout="centered")


# --------------------------------
# Load trained model once and cache it across reruns
# --------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python train.py` first.")
    st.stop()

model = load_model()

st.title("💊 Health Insurance Cost Prediction")
st.write("Enter the details below to predict yearly medical insurance charges.")

# --------------------------------
# User Inputs (ranges match the training data: age 18-64, BMI ~16-53, 0-5 children)
# --------------------------------
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=18, max_value=64, value=25)
    bmi = st.number_input("BMI", min_value=15.0, max_value=55.0, value=25.0, step=0.1)
    children = st.number_input("Number of Children", min_value=0, max_value=5, value=0)
with col2:
    sex = st.selectbox("Sex", ["male", "female"])
    smoker = st.selectbox("Smoker", ["no", "yes"])
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

# --------------------------------
# Prediction
# --------------------------------
if st.button("Predict Insurance Cost"):
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
    }])

    processed_input = preprocess_dataframe(input_data)
    prediction = model.predict(processed_input)[0]

    # The dataset is from the US, so charges are in US dollars
    st.success(f"💰 Estimated Insurance Cost: $ {prediction:,.2f} per year")
    st.caption("Estimate from a model trained on the public US 'insurance.csv' dataset.")
