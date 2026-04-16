# Hotel Demand Forecasting

## Overview
This project focuses on forecasting hotel booking demand using machine learning models. The objective is to analyze booking patterns, compare predictive models, and identify the most important features affecting hotel demand.

## Key Features
- Demand forecasting using machine learning
- Model comparison across multiple algorithms
- Error analysis and residual evaluation
- Feature importance analysis
- Visual performance reporting

## Models Used
- Random Forest Regressor
- Ridge Regression
- XGBoost Regressor

## Dataset
This project uses hotel booking data for forecasting demand patterns.

The full dataset is not included in this repository. Please place the dataset file in the project folder before running the code.

## Workflow
1. Load and preprocess hotel booking data
2. Perform feature engineering
3. Train multiple regression models
4. Evaluate model performance
5. Compare models using visualizations
6. Interpret feature importance and prediction errors

## Example Outputs

### Random Forest - Actual vs Predicted
<img width="2965" height="2369" alt="RANDOMFOREST_actual_vs_predicted_rf" src="https://github.com/user-attachments/assets/8d90122a-8611-4991-a8c8-2cee0fd55f72" />

### Random Forest - Feature Importance
<img width="3562" height="2364" alt="RANDOMFOREST_feature_importance_rf" src="https://github.com/user-attachments/assets/5ce78499-2c9b-4743-9107-e37ec0e3f53c" />

### XGBoost - Actual vs Predicted
<img width="2965" height="2369" alt="XGBOOST_actual_vs_predicted_xgb" src="https://github.com/user-attachments/assets/efaeb5d6-e15b-44ca-ac52-535889f114c3" />

### XGBoost - Feature Importance
<img width="3563" height="2368" alt="XGBOOST_feature_importance_xgb" src="https://github.com/user-attachments/assets/bb424ec4-2297-4123-85e0-f3ccd286e69e" />

## Insights
- Tree-based models capture hotel demand patterns effectively
- Feature importance analysis helps identify the strongest booking drivers
- Error distribution plots provide insight into model stability
- Model comparison supports selecting the best approach for forecasting tasks

## Tech Stack
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost

## How to Run
```bash
pip install -r requirements.txt
python hotel_forecasting.py
