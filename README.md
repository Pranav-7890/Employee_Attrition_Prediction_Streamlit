# Employee Attrition Prediction Web Application

## Problem Statement
Employee attrition poses significant costs to organizations in recruitment and onboarding. This project builds and evaluates five machine learning classifiers to predict whether an employee will leave the company based on demographic, job role, and compensation features.

## Dataset Description
- **Source:** IBM HR Analytics Employee Attrition Dataset
- **Instances:** 1,470 employee records
- **Features:** 30+ input features including Age, MonthlyIncome, OverTime, JobSatisfaction, and YearsAtCompany.
- **Target Variable:** `Attrition` (1 = Yes, 0 = No)

## Github Repository Link
https://github.com/Pranav-7890/Employee_Attrition_Prediction_Streamlit

## Streamlit App Link
https://pranav-employee-attrition-prediction.streamlit.app

## Models Used & Evaluation Metrics

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 0.8741 | 0.8057 | 0.6923 | 0.3830 | 0.4932 | 0.4525 |
| Decision Tree | 0.7823 | 0.5948 | 0.3191 | 0.3191 | 0.3191 | 0.1896 |
| KNN | 0.8537 | 0.6780 | 0.6667 | 0.1702 | 0.2712 | 0.2853 |
| Naive Bayes | 0.7483 | 0.7441 | 0.3483 | 0.6596 | 0.4559 | 0.3388 |
| Random Forest | 0.8435 | 0.7890 | 0.5455 | 0.1277 | 0.2069 | 0.2074 |

## Observations on Model Performance

| ML Model Name | Observation about model performance |
| :--- | :--- |
| **Logistic Regression** | Achieved the highest overall accuracy (87.41%), AUC (0.8057), and MCC (0.4525). It handled linear relationships well after feature scaling. |
| **Decision Tree** | Underperformed with the lowest AUC (0.5948) and MCC (0.1896), showing signs of overfitting on training data. |
| **KNN** | Showed high accuracy (85.37%) but very low recall (17.02%), struggling with class imbalance. |
| **Naive Bayes** | Delivered the highest recall (65.96%), identifying the most actual attrition cases, though at the expense of lower precision. |
| **Random Forest** | Achieved strong accuracy (84.35%) and AUC (0.7890), but suffered from low recall on the minority class. |
| **Overall Winner** | **Logistic Regression** is the best performing overall model across accuracy, AUC, F1, and MCC scores. |
