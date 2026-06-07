## AI-Powered Customer Churn Prediction

## Project Overview
Predict which customers are likely to leave using Machine Learning.
Built with XGBoost and deployed via Streamlit Dashboard.

## Results
- Accuracy: 79%
- AUC-ROC Score: 0.84

## Risk Levels
- High Risk (above 70%) - Immediate outreach needed
- Medium Risk (40 to 70%) - Enroll in loyalty program
- Low Risk (below 40%) - Monitor and upsell

## Tech Stack
- Python, Pandas, NumPy
- XGBoost, Scikit-learn
- Matplotlib, Seaborn
- Streamlit

## Files
- Churn_Model_Prediction.ipynb - Full ML code
- app.py - Streamlit Dashboard
- churn_model.pkl - Trained model
- Customers.csv - Dataset

## How to Run
pip install streamlit, xgboost ,scikit-learn ,pandas
streamlit run app.py

## Dataset
IBM Telco Customer Churn Dataset from Kaggle
- 7,043 customers
- 21 features
