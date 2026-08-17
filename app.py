import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, matthews_corrcoef, 
    confusion_matrix, classification_report
)

# Page setup
st.set_page_config(page_title="Employee Attrition Predictor", layout="wide")

st.title("💼 Employee Attrition Prediction Dashboard")
st.write("Upload test data, select a trained model, and evaluate prediction performance.")

# Sidebar Controls
st.sidebar.header("User Controls")

# File Upload
uploaded_file = st.sidebar.file_uploader("Upload Test CSV", type=["csv"])

# Model Selection Dropdown
model_option = st.sidebar.selectbox(
    "Select Model",
    (
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
        "Random Forest"
    )
)

# Map selected model to file name
model_files = {
    "Logistic Regression": "model/logistic_regression.pkl",
    "Decision Tree": "model/decision_tree.pkl",
    "KNN": "model/knn.pkl",
    "Naive Bayes": "model/naive_bayes.pkl",
    "Random Forest": "model/random_forest.pkl"
}

if uploaded_file is not None:
    # Load dataset
    df = pd.read_csv(uploaded_file)
    st.subheader("Data Preview")
    st.dataframe(df.head(), use_container_width=True)

    if "Attrition" not in df.columns:
        st.error("The uploaded CSV must contain the 'Attrition' target column.")
    else:
        # Separate features and target
        X_test = df.drop(columns=["Attrition"])
        y_test = df["Attrition"]

        # Load scaler and model
        try:
            scaler = joblib.load("model/scaler.pkl")
            model = joblib.load(model_files[model_option])

            # Apply scaling for models that require scaled inputs
            if model_option in ["Logistic Regression", "KNN"]:
                X_eval = scaler.transform(X_test)
            else:
                X_eval = X_test

            # Predictions
            y_pred = model.predict(X_eval)
            y_proba = model.predict_proba(X_eval)[:, 1] if hasattr(model, "predict_proba") else y_pred

            # Calculate Evaluation Metrics
            acc = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_proba)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            mcc = matthews_corrcoef(y_test, y_pred)

            st.markdown("---")
            st.subheader(f"📊 Performance Metrics for {model_option}")

            # Metric Cards Display
            col1, col2, col3 = st.columns(3)
            col1.metric("Accuracy", f"{acc:.4f}")
            col2.metric("AUC Score", f"{auc:.4f}")
            col3.metric("Precision", f"{prec:.4f}")

            col4, col5, col6 = st.columns(3)
            col4.metric("Recall", f"{rec:.4f}")
            col5.metric("F1 Score", f"{f1:.4f}")
            col6.metric("MCC Score", f"{mcc:.4f}")

            # Side-by-Side Section for Confusion Matrix and Classification Report
            st.markdown("---")
            left_col, right_col = st.columns([1, 1])

            with left_col:
                st.subheader("📉 Confusion Matrix")
                cm = confusion_matrix(y_test, y_pred)
                
                # Scaled figure size for compact display
                fig, ax = plt.subplots(figsize=(3, 2.2))
                sns.heatmap(
                    cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    annot_kws={"size": 10},
                    xticklabels=["Stayed (0)", "Left (1)"],
                    yticklabels=["Stayed (0)", "Left (1)"]
                )
                ax.set_xlabel("Predicted Label", fontsize=8)
                ax.set_ylabel("True Label", fontsize=8)
                ax.tick_params(labelsize=8)
                plt.tight_layout()
                st.pyplot(fig, use_container_width=False)

            with right_col:
                st.subheader("📋 Classification Report")
                report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
                report_df = pd.DataFrame(report_dict).transpose().round(4)
                st.dataframe(report_df, use_container_width=True)

        except Exception as e:
            st.error(f"Error loading model files: {e}")
else:
    st.info("Please upload `test_data.csv` using the sidebar to run predictions.")