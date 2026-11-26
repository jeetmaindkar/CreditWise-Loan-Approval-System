import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(page_title="CreditWise | Loan Approval", page_icon="💳", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1180px;}
.hero {padding: 1.5rem 1.8rem; border-radius: 16px; background: linear-gradient(120deg,#102a43,#176b87); color: white; margin-bottom: 1.2rem;}
.hero h1 {color:white; margin:0;}
.hero p {color:#e5f4f7; margin:.4rem 0 0;}
div[data-testid="stMetric"] {background:white; padding:1rem; border-radius:12px; border:1px solid #e7edf3;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    model_files = {
        "Logistic Regression": "logistic_regression.joblib",
        "KNN": "knn.joblib",
        "Gaussian Naive Bayes": "gaussian_naive_bayes.joblib",
    }
    return {name: joblib.load(MODEL_DIR / filename) for name, filename in model_files.items()}

@st.cache_data
def load_metrics():
    path = MODEL_DIR / "model_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

st.markdown("""
<div class="hero">
  <h1>💳 CreditWise</h1>
  <p>Loan Approval Prediction System — enter applicant details and get an instant prediction.</p>
</div>
""", unsafe_allow_html=True)

try:
    models = load_models()
except Exception as e:
    st.error("Could not load the trained models. Please keep the complete project folder structure intact.")
    st.exception(e)
    st.stop()

with st.sidebar:
    st.header("Prediction Settings")
    selected_model = st.selectbox("Select ML Model", list(models.keys()))
    st.caption("The model is pre-trained. Your details are used only to generate a prediction.")

st.subheader("Applicant Details")
with st.form("loan_application"):
    a, b, c = st.columns(3)
    with a:
        applicant_income = st.number_input("Applicant Income", min_value=0.0, value=25000.0, step=1000.0)
        coapplicant_income = st.number_input("Co-applicant Income", min_value=0.0, value=0.0, step=1000.0)
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        employment_status = st.selectbox("Employment Status", ["Contract", "Salaried", "Self-employed", "Unemployed"])
        marital_status = st.selectbox("Marital Status", ["Married", "Single"])
        dependents = st.number_input("Dependents", min_value=0, max_value=20, value=0)
    with b:
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700)
        existing_loans = st.number_input("Existing Loans", min_value=0, max_value=50, value=0)
        dti_ratio = st.number_input("DTI Ratio", min_value=0.0, max_value=1.0, value=0.30, step=0.01, format="%.2f")
        savings = st.number_input("Savings", min_value=0.0, value=50000.0, step=1000.0)
        collateral_value = st.number_input("Collateral Value", min_value=0.0, value=0.0, step=1000.0)
        loan_amount = st.number_input("Loan Amount", min_value=0.0, value=200000.0, step=5000.0)
    with c:
        loan_term = st.selectbox("Loan Term (Months)", [12, 24, 36, 48, 60, 72, 84], index=2)
        loan_purpose = st.selectbox("Loan Purpose", ["Business", "Car", "Education", "Home", "Personal"])
        property_area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"])
        education_level = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        employer_category = st.selectbox("Employer Category", ["Business", "Government", "MNC", "Private", "Unemployed"])
    submitted = st.form_submit_button("🔍 Predict Loan Approval", type="primary", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([{
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Employment_Status": employment_status,
        "Age": age,
        "Marital_Status": marital_status,
        "Dependents": dependents,
        "Credit_Score": credit_score,
        "Existing_Loans": existing_loans,
        "DTI_Ratio": dti_ratio,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Education_Level": education_level,
        "Gender": gender,
        "Employer_Category": employer_category,
    }])
    model = models[selected_model]
    try:
        prediction = str(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        class_names = list(model.classes_)
        approval_probability = float(probabilities[class_names.index("Yes")]) if "Yes" in class_names else None

        st.markdown("---")
        st.subheader("Prediction Result")
        left, right = st.columns(2)
        with left:
            if prediction == "Yes":
                st.success("## ✅ Loan Approval: YES")
                st.write("The selected model predicts this application as likely to be approved.")
            else:
                st.error("## ❌ Loan Approval: NO")
                st.write("The selected model predicts this application as likely to be rejected.")
        with right:
            if approval_probability is not None:
                st.metric("Estimated Approval Probability", f"{approval_probability * 100:.2f}%")
                st.progress(approval_probability)
        st.caption(f"Model used: {selected_model}")
        st.warning("Educational prediction only. This is not a real bank decision, loan offer, or guarantee of approval.")
    except Exception as e:
        st.error("Prediction failed. Please verify the inputs and model files.")
        st.exception(e)

with st.expander("Model Evaluation & Performance"):
    score_data = load_metrics()
    if score_data:
        st.dataframe(pd.DataFrame(score_data).T, use_container_width=True)
    else:
        st.info("No saved model metrics were found.")

st.caption("CreditWise · Academic project")
