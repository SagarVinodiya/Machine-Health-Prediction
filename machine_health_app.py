import streamlit as st
import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load('trained_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("Machine Health Prediction Dashboard")
st.markdown("Upload a CSV file with machine sensor data to predict health status.")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("Uploaded Data Preview:")
    st.dataframe(data.head())

    # Preprocess the uploaded data
    if 'UDI' in data.columns: data = data.drop(columns=['UDI'])
    if 'Product ID' in data.columns: data = data.drop(columns=['Product ID'])
    if 'Failure Type' in data.columns: data = data.drop(columns=['Failure Type'])
    if 'Type' in data.columns:
        le = joblib.load('label_encoder.pkl') if 'label_encoder.pkl' in joblib.os.listdir() else None
        if le:
            data['Type'] = le.transform(data['Type'])
        else:
            data['Type'] = data['Type'].astype('category').cat.codes

    X = scaler.transform(data.drop(columns=['Target'], errors='ignore'))

    # Make Predictions
    predictions = model.predict(X)
    data['Prediction'] = ['Healthy ✅' if p == 0 else 'Failure ❌' for p in predictions]

    st.subheader("Prediction Results:")
    st.dataframe(data)

    # Summary Metrics
    total = len(predictions)
    healthy = sum(predictions == 0)
    failure = sum(predictions == 1)
    st.metric("Total Machines", total)
    st.metric("Healthy", healthy)
    st.metric("Failures", failure)

    # Bar Chart Visualization
    st.subheader("Health Status Distribution")
    st.bar_chart(pd.Series(predictions).map({0: 'Healthy', 1: 'Failure'}).value_counts())

