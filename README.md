# InSure: Healthcare Provider Fraud Detection

A Streamlit app that scores healthcare providers by fraud risk, using their inpatient and outpatient claims.

## Features
- Dashboard with monthly claim trends and flagged providers
- Review list of high-risk providers, downloadable as CSV
- Look up a single provider and compare it with the median
- Model performance: ROC-AUC, confusion matrix and feature importance
- Adjustable risk threshold

## How it works
Claims are summarised per provider (total, average and number of claims, plus average inpatient claim duration). An XGBoost model is trained on these, with SMOTE to handle the class imbalance.

## Tech stack
Python, Streamlit, pandas, scikit-learn, imbalanced-learn, XGBoost, Altair

## How to run
```
pip install -r requirements.txt
python -m streamlit run app.py
```
Then upload these CSV files in the sidebar:
- providers: `Provider`, `PotentialFraud`
- inpatient: `Provider`, `InscClaimAmtReimbursed`, `ClaimStartDt`, `ClaimEndDt`
- outpatient: `Provider`, `InscClaimAmtReimbursed`, `ClaimStartDt`

## Note
A high risk score means a provider is worth reviewing. It is not proof of fraud.
