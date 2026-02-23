import streamlit as st
import pickle
import os
from utils.predict import predict_grade, get_letter_grade

# Load the trained model and scaler
MODEL_PATH = 'models/student_model.pkl'
SCALER_PATH = 'models/scaler.pkl'

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
else:
    st.error("Model or scaler not found. Please train the model first.")
    st.stop()

# Streamlit app
st.title("Student Performance Predictor")

st.header("Enter Student Details")

study_hours = st.number_input("Study Hours per Week", min_value=0.0, max_value=40.0, value=10.0)
attendance = st.number_input("Attendance Percentage", min_value=0.0, max_value=100.0, value=80.0)
assignment_score = st.number_input("Assignment Score", min_value=0.0, max_value=100.0, value=75.0)
previous_grade = st.number_input("Previous Grade (Numeric)", min_value=0.0, max_value=100.0, value=70.0)

if st.button("Predict Final Grade"):
    input_data = {
        'study_hours': study_hours,
        'attendance': attendance,
        'assignment_score': assignment_score,
        'previous_grade': previous_grade
    }
    predicted_numeric = predict_grade(model, scaler, input_data)
    predicted_letter = get_letter_grade(predicted_numeric)

    st.success(f"Predicted Final Grade: {predicted_numeric:.2f} ({predicted_letter})")

st.header("Optional: Visualizations")
# For visualizations, perhaps add buttons to show plots, but since streamlit, need to handle figures.

# But for now, skip or add simple.

# To show feature importance if Random Forest
if hasattr(model, 'feature_importances_'):
    st.subheader("Feature Importance")
    import matplotlib.pyplot as plt
    import numpy as np
    features = ['study_hours', 'attendance', 'assignment_score', 'previous_grade']
    importances = model.feature_importances_
    fig, ax = plt.subplots()
    ax.barh(features, importances)
    st.pyplot(fig)