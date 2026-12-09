import streamlit as st
import pandas as pd
import os
import json
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(
page_title="Geldium AI Dashboard",
page_icon="💰",
layout="wide"
)
# Load customer dataset
df = pd.read_csv("data/customers.csv")
st.title("💰 Geldium AI Dashboard")

st.subheader("Welcome to Geldium!")

st.write("Your financial dashboard is ready.")

st.success("Streamlit is successfully connected!")
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import sqlite3
from pathlib import Path

st.set_page_config(
    page_title="Geldium AI Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("Geldium AI-Powered Analytics Dashboard")
st.caption("Customer Delinquency Prediction System")

# Load dataset and trained model
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data = pd.read_csv(os.path.join(BASE_DIR, "data", "customers.csv"))
model = joblib.load("models/logistic_model.pkl")

# Database connection
Path("database").mkdir(exist_ok=True)

conn = sqlite3.connect(
    "database/geldium.db"
)

conn.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    missed_payments INTEGER,
    credit_utilization REAL,
    monthly_income REAL,
    outstanding_debt REAL,
    payment_history_score REAL,
    probability REAL,
    risk_category TEXT
)
""")

# Overview
st.header("Customer Overview")

total = len(data)
delinquent = int(data["delinquent"].sum())
non_delinquent = total - delinquent

c1, c2, c3 = st.columns(3)

c1.metric("Total Customers", total)
c2.metric("Delinquent Customers", delinquent)
c3.metric("Non-Delinquent Customers", non_delinquent)

# Charts
st.subheader("Customer Analytics")

fig = px.pie(
    data,
    names="delinquent",
    title="Customer Delinquency Distribution",
    hole=0.4
)

st.plotly_chart(fig, use_container_width=True)

fig2 = px.histogram(
    data,
    x="credit_utilization",
    color="delinquent",
    title="Credit Utilization Analysis"
)

st.plotly_chart(fig2, use_container_width=True)

# Prediction
st.header("AI Delinquency Prediction")

with st.form("prediction_form"):

    missed = st.number_input(
        "Previous Missed Payments",
        min_value=0,
        max_value=50,
        value=0
    )

    utilization = st.number_input(
        "Credit Utilization (%)",
        min_value=0.0,
        max_value=100.0,
        value=30.0
    )

    income = st.number_input(
        "Monthly Income (₹)",
        min_value=1.0,
        value=30000.0
    )

    debt = st.number_input(
        "Outstanding Debt (₹)",
        min_value=0.0,
        value=20000.0
    )

    history = st.number_input(
        "Payment History Score",
        min_value=0,
        max_value=100,
        value=80
    )

    submitted = st.form_submit_button(
        "Predict Customer Risk"
    )

if submitted:

    customer = pd.DataFrame([{
        "previous_missed_payments": missed,
        "credit_utilization": utilization,
        "monthly_income": income,
        "outstanding_debt": debt,
        "payment_history_score": history
    }])

    probability = model.predict_proba(customer)[0][1]

    category = (
        "High Risk" if probability >= 0.5
        else "Low Risk"
    )

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Delinquency Probability",
        f"{probability * 100:.2f}%"
    )

    st.write("Risk Category:", category)

    conn.execute("""
        INSERT INTO predictions (
            missed_payments,
            credit_utilization,
            monthly_income,
            outstanding_debt,
            payment_history_score,
            probability,
            risk_category
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        missed,
        utilization,
        income,
        debt,
        history,
        float(probability),
        category
    ))

    conn.commit()

    st.success("Prediction saved to database!")

st.header("Prediction History")

history_data = pd.read_sql_query(
    "SELECT * FROM predictions ORDER BY id DESC",
    conn
)

st.dataframe(
    history_data,
    use_container_width=True
)
# ==========================================
# CUSTOMER PREDICTION MODULE
# ==========================================

st.header("Customer Prediction Module")

st.write("Enter customer financial details to predict delinquency risk.")

with st.form("customer_prediction_form"):

    monthly_income = st.number_input(
        "Monthly Income",
        min_value=0.0,
        value=30000.0
    )

    outstanding_debt = st.number_input(
        "Outstanding Debt",
        min_value=0.0,
        value=10000.0
    )

    credit_utilization = st.number_input(
        "Credit Utilization (%)",
        min_value=0.0,
        max_value=100.0,
        value=40.0
    )

    previous_missed_payments = st.number_input(
        "Previous Missed Payments",
        min_value=0,
        value=0
    )

    payment_history = st.number_input(
        "Payment History Score",
        min_value=0,
        value=80
    )

    predict_button = st.form_submit_button("Predict Customer Risk")

if predict_button:

    customer_input = pd.DataFrame([{
        "previous_missed_payments": previous_missed_payments,
        "credit_utilization": credit_utilization,
        "monthly_income": monthly_income,
        "outstanding_debt": outstanding_debt,
        "payment_history": payment_history
    }])

    prediction = model.predict(customer_input)[0]

    probability = model.predict_proba(customer_input)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("High Risk: Customer is likely to be delinquent.")
    else:
        st.success("Low Risk: Customer is likely to be non-delinquent.")

    st.metric("Delinquency Probability", f"{probability * 100:.2f}%")


conn.close()



# MODEL EVALUATION

st.header("Model Evaluation")

evaluation_path = os.path.join(BASE_DIR, "models", "evaluation.json")

if os.path.exists(evaluation_path):
    with open(evaluation_path, "r") as file:
        metrics = json.load(file)

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
    col2.metric("Precision", f"{metrics['Precision']:.2%}")
    col3.metric("Recall", f"{metrics['Recall']:.2%}")

    col4, col5 = st.columns(2)

    col4.metric("F1 Score", f"{metrics['F1 Score']:.2%}")
    col5.metric("ROC-AUC", f"{metrics['ROC-AUC']:.2%}")

else:
    st.warning("Evaluation file not found. Train the model first.")



# CONFUSION MATRIX

st.subheader("Confusion Matrix")

from sklearn.metrics import confusion_matrix
import plotly.express as px
correlation = df.corr(numeric_only=True)

fig = px.imshow(
    correlation,
    text_auto=True,
    color_continuous_scale="RdBu_r",
    aspect="auto",
    title="Customer Feature Correlation Heatmap"
)

fig.update_layout(
    height=500,
    xaxis_title="Features",
    yaxis_title="Features"
)

st.plotly_chart(fig, use_container_width=True)


# ROC CURVE

st.subheader("ROC Curve")

from sklearn.metrics import roc_curve, auc
import plotly.graph_objects as go

evaluation_data = pd.read_csv(
    os.path.join(BASE_DIR, "data", "customers.csv")
)

FEATURES = [
    "previous_missed_payments",
    "credit_utilization",
    "monthly_income",
    "outstanding_debt",
    "payment_history_score"
]

X = evaluation_data[FEATURES]
y = evaluation_data["delinquent"]

model_data = joblib.load(
    os.path.join(BASE_DIR, "models", "logistic_model.pkl")
)

if isinstance(model_data, dict):
    model = model_data["model"]
else:
    model = model_data

probabilities = model.predict_proba(X)[:, 1]

fpr, tpr, thresholds = roc_curve(y, probabilities)
roc_auc_value = auc(fpr, tpr)

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=fpr,
    y=tpr,
    mode="lines",
    name=f"ROC Curve (AUC = {roc_auc_value:.2f})"
))

fig.add_trace(go.Scatter(
    x=[0, 1],
    y=[0, 1],
    mode="lines",
    name="Random Guess",
    line=dict(dash="dash")
))

fig.update_layout(
    title="Receiver Operating Characteristic Curve",
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate"
)

st.plotly_chart(fig, use_container_width=True)


# FEATURE CORRELATION HEATMAP

st.subheader("Customer Feature Correlation Heatmap")

correlation_data = pd.read_csv(
    os.path.join(BASE_DIR, "data", "customers.csv")
)

correlation = correlation_data.select_dtypes(
    include="number"
).drop(columns=["delinquent"], errors="ignore").corr()

fig = px.imshow(
    correlation,
    text_auto=True,
    color_continuous_scale="RdBu_r",
    aspect="auto",
    title="Customer Feature Correlation Heatmap"
)

st.plotly_chart(fig, use_container_width=True)

# BULK CUSTOMER CSV PREDICTION

st.header("Bulk Customer Prediction")

uploaded_file = st.file_uploader(
    "Upload Customer CSV File",
    type=["csv"],
    key="bulk_customer_upload"
)

if uploaded_file is not None:
    try:
        bulk_data = pd.read_csv(uploaded_file)

        if bulk_data.empty:
            st.error("The uploaded CSV file is empty.")
            st.stop()

        st.subheader("CSV Data Validation")

        missing_values = bulk_data.isnull().sum().sum()
        duplicate_records = bulk_data.duplicated().sum()

        col1, col2 = st.columns(2)
        col1.metric("Missing Values", int(missing_values))
        col2.metric("Duplicate Records", int(duplicate_records))

        if missing_values > 0:
            st.warning("CSV contains missing values.")

        if duplicate_records > 0:
            st.warning("CSV contains duplicate records.")

        if missing_values == 0 and duplicate_records == 0:
            st.success("CSV data validation completed successfully.")

    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV file has no data or column headings.")
        st.stop()
   
    required_features = [
        "previous_missed_payments",
        "credit_utilization",
        "monthly_income",
        "outstanding_debt",
        "payment_history_score"
    ]

    if all(col in bulk_data.columns for col in required_features):

        model_data = joblib.load(
            os.path.join(BASE_DIR, "models", "logistic_model.pkl")
        )

        if isinstance(model_data, dict):
            prediction_model = model_data["model"]
        else:
            prediction_model = model_data

        probabilities = prediction_model.predict_proba(
            bulk_data[required_features]
        )[:, 1]

        bulk_data["Delinquency Probability"] = probabilities * 100

        bulk_data["Risk Category"] = [
            "High Risk" if p >= 0.5 else "Low Risk"
            for p in probabilities
        ]

        st.subheader("Bulk Prediction Results")
        st.dataframe(bulk_data, use_container_width=True)

        csv_output = bulk_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Prediction Results",
            csv_output,
            "customer_predictions.csv",
            "text/csv"
        )

    else:
        st.error("CSV file is missing required customer feature columns.")


# CUSTOMER RISK DISTRIBUTION CHART

st.header("Customer Risk Distribution")

risk_counts = correlation_data["delinquent"].map({
    0: "Low Risk",
    1: "High Risk"
}).value_counts()

fig = px.pie(
    names=risk_counts.index,
    values=risk_counts.values,
    title="Customer Risk Distribution",
    hole=0.4
)

st.plotly_chart(fig, use_container_width=True)


# CUSTOMER RISK SUMMARY

st.header("Customer Risk Summary")

total_customers = len(correlation_data)

high_risk = (correlation_data["delinquent"] == 1).sum()

low_risk = (correlation_data["delinquent"] == 0).sum()

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", total_customers)
col2.metric("High-Risk Customers", high_risk)
col3.metric("Low-Risk Customers", low_risk)

# CUSTOMER RISK PERCENTAGE CHART

st.header("Customer Risk Percentage")

risk_percentages = (
    correlation_data["delinquent"]
    .value_counts(normalize=True)
    .mul(100)
    .rename(index={0: "Low Risk", 1: "High Risk"})
)

fig = px.bar(
    x=risk_percentages.index,
    y=risk_percentages.values,
    title="Percentage of Low-Risk and High-Risk Customers",
    labels={
        "x": "Risk Category",
        "y": "Percentage (%)"
    },
    text_auto=".2f"
)

st.plotly_chart(fig, use_container_width=True)

# CUSTOMER RISK INSIGHTS

st.header("Customer Risk Insights")

total = len(correlation_data)

high_percentage = (high_risk / total) * 100
low_percentage = (low_risk / total) * 100

if high_risk > low_risk:
    st.warning(
        f"High-risk customers are the majority: {high_percentage:.2f}%."
    )
else:
    st.success(
        f"Low-risk customers are the majority: {low_percentage:.2f}%."
    )

st.write(
    f"Out of {total} customers, {high_risk} are classified as High Risk "
    f"and {low_risk} are classified as Low Risk."
)

st.info(
    "Business Recommendation: Monitor high-risk customers regularly "
    "and consider suitable payment reminders or support."
)

# CUSTOMER DATA TABLE

st.header("Customer Data Table")

st.write("View customer records and their delinquency status.")

st.dataframe(
    correlation_data,
    use_container_width=True,
    height=400
)

st.caption("Dataset contains 1,000 synthetic customer records.")

# CUSTOMER SEARCH AND FILTER

st.header("Customer Search and Filter")

search_text = st.text_input("Search Customer")

risk_filter = st.selectbox(
    "Select Risk Category",
    ["All", "High Risk", "Low Risk"]
)

filtered_data = correlation_data.copy()

if search_text:
    filtered_data = filtered_data[
        filtered_data.astype(str).apply(
            lambda row: row.str.contains(
                search_text, case=False
            ).any(),
            axis=1
        )
    ]

if risk_filter == "High Risk":
    filtered_data = filtered_data[
        filtered_data["delinquent"] == 1
    ]

elif risk_filter == "Low Risk":
    filtered_data = filtered_data[
        filtered_data["delinquent"] == 0
    ]

st.dataframe(filtered_data, use_container_width=True)

st.write("Matching Customers:", len(filtered_data))

# DOWNLOAD CUSTOMER DATASET

st.header("Download Customer Dataset")

csv_data = correlation_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Original Customer Dataset",
    data=csv_data,
    file_name="geldium_customer_dataset.csv",
    mime="text/csv"
)

# ABOUT GELDIUM AI DASHBOARD

st.header("About Geldium AI Dashboard")

st.write("""
**Project Title:** Geldium AI Analytics Dashboard

**Project Purpose:**
To analyze customer financial data and predict the likelihood
of payment delinquency using Machine Learning.

**Machine Learning Algorithm:**
Logistic Regression

**Technologies Used:**
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- SQLite

**Dataset:**
1,000 synthetically generated customer records.

**Main Features:**
- Customer Data Analytics
- Delinquency Prediction
- Risk Classification
- Model Evaluation
- Bulk CSV Prediction
- Data Visualization

**Limitation:**
This is an academic demonstration using synthetic data.
Its predictions are not validated for real-world lending decisions.
""")