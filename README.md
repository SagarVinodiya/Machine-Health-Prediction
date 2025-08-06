# 🏭 Machine Health Prediction Dashboard

A Machine Learning project to predict machine health status (Healthy or Failure) based on sensor data using Random Forest, SVM, Logistic Regression, and KNN models. This dashboard is built with **Streamlit** for interactive predictions and **Python scikit-learn** for model training.

---

## 📊 Features
- Train multiple ML models (Random Forest, SVM, Logistic Regression, KNN)
- Evaluate model performance (Accuracy, Precision, Recall, F1-Score)
- Export metrics and confusion matrices to CSV (for Power BI dashboards)
- Interactive Streamlit Web App for uploading CSV & viewing live predictions
- Bar Chart Visualizations of Health Distribution

---

## 📁 Project Structure
|-- confusion_matrices.csv
|-- confusion_matrix_export.py
|-- machine_health_app.py # Streamlit App Script
|-- machine_health_prediction.py # Simple ML Prediction Script
|-- model_comparison.py # Compare multiple models
|-- model_performance_results.csv # Model metrics exported
|-- predictive_maintenance.csv # Dataset
|-- requirements.txt # Python dependencies
|-- scaler.pkl # Scaler object file
|-- train_and_save_model.py # Model training & saving
|-- trained_model.pkl # Trained Random Forest Model
