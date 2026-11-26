# CreditWise – Loan Approval Prediction System

Live Demo: [Click Here to Try CreditWise](https://creditwise-loan-approval-sys.streamlit.app/)

A Streamlit app based on the supplied CreditWise notebook. Applicants enter their information directly in the form. **No database setup and no CSV upload are required to use the app.**

## Models
- Logistic Regression
- KNN (n_neighbors=5)
- Gaussian Naive Bayes

The trained preprocessing-and-model pipelines are saved in `models/`. The app loads them automatically.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project layout
```text
CreditWise_Direct_Prediction/
├── app.py
├── requirements.txt
├── README.md
├── dataset/loan_approval_data.csv
└── models/
    ├── logistic_regression.joblib
    ├── knn.joblib
    ├── gaussian_naive_bayes.joblib
    └── model_metrics.json
```

The dataset is included for reproducibility and model retraining, but the app does not ask users to upload it. `Applicant_ID` is not used as a feature. Missing values, encoding and scaling are handled inside each saved pipeline.

**Disclaimer:** Predictions are educational estimates based on the supplied dataset, not real lending decisions.
