# Loan Default Risk Prediction

A machine learning pipeline that predicts the probability a borrower will default on a loan, built on the Lending Club dataset (~1.3M loan records). Includes model comparison, interpretability analysis (SHAP), and a live interactive demo.

## 🎯 Problem
Banks need to assess default risk before approving loans. This project builds and compares several classification models to predict whether a loan will be **Fully Paid** or **Charged Off**, using only information available at the time of loan approval (no post-outcome data leakage).

## 📊 Dataset
- Source: [Lending Club Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club), 2007–2018
- ~2.26M raw records → filtered to ~1.34M with clear outcomes (Fully Paid / Charged Off)
- 22 raw features → 70 after cleaning and one-hot encoding

## 🔧 Pipeline
1. **Data cleaning** — handled missing values, fixed data types (`term`, `emp_length`), removed leakage-prone columns (e.g. `total_pymnt`, `recoveries`)
2. **Feature engineering** — one-hot encoded categorical variables (sub_grade, home_ownership, purpose, verification_status)
3. **Modeling** — compared 4 models:
   - Logistic Regression (baseline, scaled + unscaled)
   - Random Forest (basic + tuned)
   - XGBoost
4. **Evaluation** — precision/recall/F1 (not just accuracy, given ~80/20 class imbalance)
5. **Interpretability** — feature importance + SHAP values
6. **Deployment** — interactive Streamlit demo

## 📈 Results

| Model | Accuracy | Recall (Default) | Precision (Default) | F1 (Default) |
|---|---|---|---|---|
| Logistic Regression (scaled) | 0.64 | 0.68 | 0.31 | 0.43 |
| Random Forest (tuned) | 0.69 | 0.59 | 0.34 | 0.43 |
| **XGBoost** | 0.66 | 0.67 | 0.33 | **0.44** |

XGBoost achieved the best F1 score for the default class, balancing the recall a bank needs (catching real defaulters) with reasonable precision.

## 🔍 Key Insights
- Interest rate, loan term, and FICO score are the strongest predictors of default
- SHAP analysis confirms directionally sensible patterns (e.g. lower FICO → higher risk), validating the model learned genuine signal, not noise
- Note: `int_rate` is partly circular, since Lending Club's own risk grading informs rate-setting — discussed as a limitation

## 🖥️ Demo
Run the interactive risk predictor locally:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🛠️ Tech Stack
Python, pandas, scikit-learn, XGBoost, SHAP, Streamlit, matplotlib

## 📁 Repo Structure
```
├── loan_default_analysis.py   # Full data pipeline + model training
├── app.py                      # Streamlit demo app
├── xgb_model.pkl               # Saved trained model
├── model_columns.pkl           # Expected feature columns
├── feature_importance.png
├── shap_summary.png
└── README.md
```