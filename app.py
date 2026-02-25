# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

st.set_page_config(page_title="Loan Approval Prediction", layout="wide")

# Load trained model and columns
model = joblib.load("loan_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.title("Loan Approval Prediction System")
st.write("Enter applicant information to predict loan approval:")

# -----------------------
# User Input Form
# -----------------------
with st.form("loan_form"):
    person_age = st.number_input("Age", min_value=18, max_value=100, value=30)
    person_gender = st.selectbox("Gender", ["Male", "Female"])
    person_education = st.selectbox("Education", ["High School", "College", "Graduate"])
    person_income = st.number_input("Monthly Income", min_value=1000, max_value=100000, value=5000)
    person_emp_exp = st.number_input("Years of Employment", min_value=0, max_value=50, value=2)
    person_home_ownership = st.selectbox("Home Ownership", ["Rent", "Mortgage", "Own"])
    loan_amnt = st.number_input("Loan Amount", min_value=1000, max_value=1000000, value=50000)
    loan_intent = st.selectbox("Loan Intent", ["Personal", "Education", "Home Improvement", "Debt Consolidation"])
    loan_int_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=100.0, value=5.0)
    loan_percent_income = st.number_input("Loan % of Income", min_value=0.0, max_value=100.0, value=10.0)
    cb_person_cred_hist_length = st.number_input("Credit History Length (months)", min_value=0, max_value=600, value=36)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
    previous_loan_defaults_on_file = st.selectbox("Previous Defaults", ["No", "Yes"])
    
    submitted = st.form_submit_button("Predict Loan Status")

# -----------------------
# Preprocess input
# -----------------------
if submitted:
    # Create DataFrame from input
    input_dict = {
        "person_age": [person_age],
        "person_income": [person_income],
        "person_emp_exp": [person_emp_exp],
        "loan_amnt": [loan_amnt],
        "loan_int_rate": [loan_int_rate],
        "loan_percent_income": [loan_percent_income],
        "cb_person_cred_hist_length": [cb_person_cred_hist_length],
        "credit_score": [credit_score],
        "person_gender_Male": [1 if person_gender=="Male" else 0],
        "person_education_College": [1 if person_education=="College" else 0],
        "person_education_Graduate": [1 if person_education=="Graduate" else 0],
        "person_home_ownership_Mortgage": [1 if person_home_ownership=="Mortgage" else 0],
        "person_home_ownership_Own": [1 if person_home_ownership=="Own" else 0],
        "loan_intent_Education": [1 if loan_intent=="Education" else 0],
        "loan_intent_Home Improvement": [1 if loan_intent=="Home Improvement" else 0],
        "loan_intent_Personal": [1 if loan_intent=="Personal" else 0],
        "previous_loan_defaults_on_file_Yes": [1 if previous_loan_defaults_on_file=="Yes" else 0]
    }
    input_df = pd.DataFrame(input_dict)
    
    # Ensure all columns are aligned with training columns
    for col in model_columns:
        if col not in input_df.columns:
            input_df[col] = 0  # add missing column
    
    input_df = input_df[model_columns]

    # -----------------------
    # Prediction
    # -----------------------
    pred_prob = model.predict_proba(input_df)[0][1]
    pred_class = model.predict(input_df)[0]

    if pred_class == 1:
        st.success(f"✅ Loan is likely APPROVED ({pred_prob*100:.2f}% confidence)")
    else:
        st.error(f"❌ Loan is likely REJECTED ({(1-pred_prob)*100:.2f}% confidence)")

    # -----------------------
    # Display Feature Importance
    # -----------------------
    st.subheader("Feature Importance")
    importance = model.feature_importances_
    feat_df = pd.DataFrame({"Feature": model_columns, "Importance": importance})
    feat_df = feat_df.sort_values(by="Importance", ascending=False)
    fig, ax = plt.subplots(figsize=(8,5))
    sns.barplot(x="Importance", y="Feature", data=feat_df, ax=ax)
    st.pyplot(fig)

    # -----------------------
    # ROC Curve & Confusion Matrix (Optional, using full dataset)
    # -----------------------
    if st.checkbox("Show ROC Curve and Confusion Matrix"):
        # Load full dataset
        full_df_encoded = pd.get_dummies(df, drop_first=True)
        X_full = full_df_encoded.drop("loan_status", axis=1)
        y_full = full_df_encoded["loan_status"]

        y_pred_full = model.predict(X_full)
        y_prob_full = model.predict_proba(X_full)[:,1]

        # Confusion Matrix
        cm = confusion_matrix(y_full, y_pred_full)
        st.subheader("Confusion Matrix (Full Dataset)")
        fig_cm, ax_cm = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
        st.pyplot(fig_cm)

        # ROC Curve
        fpr, tpr, thresholds = roc_curve(y_full, y_prob_full)
        auc_score = roc_auc_score(y_full, y_prob_full)
        st.subheader(f"ROC Curve (AUC = {auc_score:.3f})")
        fig_roc, ax_roc = plt.subplots()
        ax_roc.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}")
        ax_roc.plot([0,1],[0,1], linestyle="--")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("ROC Curve")
        ax_roc.legend()
        st.pyplot(fig_roc)