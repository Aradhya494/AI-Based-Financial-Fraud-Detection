
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="AI Fraud Detection",
    page_icon="🔐",
    layout="wide"
)

st.title("🔐 AI-Based Financial Fraud Detection")
st.write("Intelligent Transaction Monitoring System")

# Load trained model
model = joblib.load("models/fraud_model.pkl")

# Upload transaction file
uploaded_file = st.file_uploader(
    "Upload Transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    # Remove actual labels if present
    X = data.drop(columns=["Class"], errors="ignore")

    # Predict transactions
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    data["Prediction"] = predictions
    data["Fraud Risk (%)"] = (probabilities * 100).round(2)

    fraud_count = (predictions == 1).sum()
    normal_count = (predictions == 0).sum()

    st.subheader("Transaction Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", len(data))
    col2.metric("Normal Transactions", normal_count)
    col3.metric("Fraud Detected", fraud_count)

    st.subheader("📊 Fraud Analytics")

    chart_data = pd.DataFrame(
        {
            "Transactions": [normal_count, fraud_count]
        },
        index=["Normal", "Fraud"]
    )

    st.bar_chart(chart_data)

    # Risk distribution
    st.subheader("⚠️ Fraud Risk Distribution")

    data["Risk Category"] = pd.cut(
        data["Fraud Risk (%)"],
        bins=[-1, 30, 70, 100],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )

    risk_counts = data["Risk Category"].value_counts()

    st.bar_chart(risk_counts)


    st.subheader("Transaction Results")

    st.dataframe(data, use_container_width=True)

    if fraud_count > 0:
        st.error(f"⚠️ {fraud_count} suspicious transactions detected!")
    else:
        st.success("No fraudulent transactions detected.")

    st.download_button(
        "Download Results",
        data.to_csv(index=False),
        file_name="fraud_detection_results.csv",
        mime="text/csv"
    )



