# Telecom Customer Churn Prediction using Machine Learning

# Live Demo

## Try the application here

https://telecom-customer-churn-prediction-kqfb3igrwmg2ktchjatawt.streamlit.app/

# 📷 Application Screenshots

## Home Page

![Home](screenshots/home.png)

---

## Prediction Result

![Prediction](screenshots/prediction.png)

---

## High-Risk Customer Prediction

![High Risk](screenshots/high-risk.png)

---

# Project Overview

Customer churn is one of the biggest business challenges faced by telecom companies. Retaining an existing customer is significantly more cost-effective than acquiring a new one.

This project develops an end-to-end Machine Learning solution that predicts whether a telecom customer is likely to churn based on demographic information, subscribed services, and billing details.

The solution includes:

- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Model Comparison
- Hyperparameter Tuning
- Cross Validation
- Feature Importance
- Streamlit Web Application
- Live Deployment

---

# Business Objective

The objective of this project is to identify customers who are likely to leave the telecom service so that the business can take proactive retention actions.

---

# Dataset

**Dataset:** Telco Customer Churn

Target Variable:

- 0 → Customer Stayed
- 1 → Customer Churned

---

# Technology Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Streamlit
- Joblib
- Matplotlib
- Seaborn
- Git
- GitHub

---

# Project Workflow

Business Understanding

↓

Data Cleaning

↓

Exploratory Data Analysis

↓

Feature Engineering

↓

Model Building

↓

Hyperparameter Tuning

↓

Cross Validation

↓

Feature Importance

↓

Deployment

---

# Machine Learning Models

The following models were developed and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

---

# Final Model

**Tuned XGBoost Classifier**

Selected based on overall model performance after hyperparameter tuning and evaluation.

---

# Model Evaluation

Evaluation Metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

Cross Validation:

- 5-Fold Cross Validation

Average ROC-AUC:

**0.857**

---

# Top Important Features

- Internet Service
- Contract Type
- Payment Method
- Tenure Months
- Online Security
- Streaming TV
- Dependents

---

# Business Recommendations

- Target customers using month-to-month contracts.
- Improve Fiber Optic customer experience.
- Focus retention campaigns on high-risk customers.
- Promote long-term contracts.
- Encourage adoption of value-added services.

---

# Streamlit Features

✔ Customer Information Form

✔ Real-time Prediction

✔ Churn Probability

✔ Risk Classification

✔ Business Recommendation

---

# Repository Structure


Telecom-Customer-Churn-Prediction/

│── app.py
│── Telecom-Customer-Churn-Prediction.ipynb
│── telecom_churn_xgboost_model.pkl
│── feature_columns.pkl
│── Telco_customer_churn.csv
│── requirements.txt
│── README.md
│── .gitignore


---

# Installation

Clone Repository

bash
git clone https://github.com/ManishBokadia/Telecom-Customer-Churn-Prediction.git


Install Dependencies

bash
pip install -r requirements.txt


Run Application

bash
streamlit run app.py


---

# Author

## Manish Bokadia

**Ex-Data Analyst @ Capgemini**

Skills:

- SQL
- Python
- Machine Learning
- Power BI
- Tableau
- Data Analysis
- Data Visualization

---

## If you found this project useful, consider giving it a Star!
