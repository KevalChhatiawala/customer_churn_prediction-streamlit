import os
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from datetime import datetime

# PATHS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "churn_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "churn.csv")

# LOAD MODEL & DATA
model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

# STREAMLIT CONFIG
st.set_page_config(page_title="Customer Churn Prediction App", layout="wide")

# Session state for downloadable report
if "predictions" not in st.session_state:
    st.session_state.predictions = []

# TABS
tab1, tab2 = st.tabs(["📊 EDA Dashboard", "🔮 Churn Prediction"])

#  TAB 1 — EDA + MODEL INSIGHTS
with tab1:
    st.title("📊 Customer Churn – EDA & Model Insights")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Distribution")
        fig, ax = plt.subplots()
        sns.countplot(x="Churn", data=df, ax=ax)
        st.pyplot(fig)

    with col2:
        st.subheader("Contract Type vs Churn")
        fig, ax = plt.subplots()
        sns.countplot(x="Contract", hue="Churn", data=df, ax=ax)
        plt.xticks(rotation=30)
        st.pyplot(fig)

    st.subheader("Monthly Charges vs Churn")
    fig, ax = plt.subplots()
    sns.boxplot(x="Churn", y="MonthlyCharges", data=df, ax=ax)
    st.pyplot(fig)

    # FEATURE IMPORTANCE
    st.subheader("🔥 Feature Importance (Top 15)")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    numeric_features = preprocessor.transformers_[0][2]
    categorical_features = (
        preprocessor.transformers_[1][1]
        .named_steps["onehot"]
        .get_feature_names_out(preprocessor.transformers_[1][2])
    )

    feature_names = list(numeric_features) + list(categorical_features)
    importances = classifier.feature_importances_

    fi_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values(by="Importance", ascending=False)
        .head(15)
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x="Importance", y="Feature", data=fi_df, ax=ax)
    st.pyplot(fig)

    # ROC CURVE
    st.subheader("📈 ROC Curve")

    df_eda = df.copy()

    #  CRITICAL FIX — same cleaning as training
    df_eda["TotalCharges"] = pd.to_numeric(
        df_eda["TotalCharges"], errors="coerce"
    )
    df_eda["TotalCharges"] = df_eda["TotalCharges"].fillna(
        df_eda["TotalCharges"].median()
    )

    X = df_eda.drop("Churn", axis=1)
    y = df_eda["Churn"].map({"Yes": 1, "No": 0})

    y_prob = model.predict_proba(X)[:, 1]
    fpr, tpr, _ = roc_curve(y, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    st.pyplot(fig)

# 🔮 TAB 2 — PREDICTION + DOWNLOAD
with tab2:
    st.title("🔮 Customer Churn Prediction")

    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", ["Yes", "No"])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])

    tenure = st.slider("Tenure (Months)", 0, 72, 12)

    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
    total = st.number_input("Total Charges", 0.0, 10000.0, 2000.0)

    input_df = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    if st.button("Predict Churn"):
        prob = model.predict_proba(input_df)[0][1]
        threshold = 0.40  # recall-optimized
        decision = "Churn" if prob >= threshold else "Not Churn"

        if decision == "Churn":
            st.error(f"❌ Customer WILL churn\n\nProbability: {prob:.2%}")
        else:
            st.success(f"✅ Customer will NOT churn\n\nProbability: {(1 - prob):.2%}")

        record = input_df.copy()
        record["Churn_Probability"] = prob
        record["Prediction"] = decision
        record["Timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        st.session_state.predictions.append(record)

    if st.session_state.predictions:
        st.subheader("📥 Download Prediction Report")

        report_df = pd.concat(st.session_state.predictions, ignore_index=True)
        st.dataframe(report_df)

        csv = report_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇ Download CSV Report",
            data=csv,
            file_name="churn_prediction_report.csv",
            mime="text/csv"
        ) 