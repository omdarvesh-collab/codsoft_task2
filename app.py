import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")

model = load_model()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("📊 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Home",
        "📊 Dashboard",
        "🤖 Predict Customer",
        "ℹ About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("✅ Model Loaded")

st.sidebar.info("""
Customer Churn Prediction

Algorithm:
Random Forest

Framework:
Streamlit

Language:
Python
""")

# -----------------------------
# HOME PAGE
# -----------------------------
if page == "🏠 Home":

    st.title("📊 Customer Churn Prediction")

    st.write("""
Welcome to the Customer Churn Prediction Dashboard.

This application predicts whether a customer is likely to leave the bank.

Features

✔ Upload Dataset

✔ Dashboard Analytics

✔ Customer Prediction

✔ Download Prediction

✔ Interactive Charts
""")

    st.image(
        "https://images.unsplash.com/photo-1551288049-bebda4e38f71?w=1200",
        use_container_width=True
    )

# -----------------------------
# DASHBOARD
# -----------------------------
elif page == "📊 Dashboard":

    st.title("📊 Dashboard")

    uploaded = st.file_uploader(
        "Upload CSV",
        type="csv"
    )

    if uploaded:

        df = pd.read_csv(uploaded)

        st.success("Dataset Loaded Successfully")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])

        if "Exited" in df.columns:

            churn = int(df["Exited"].sum())

            stay = len(df) - churn

            rate = round(churn / len(df) * 100, 2)

            col3.metric("Stay", stay)

            col4.metric("Churn Rate", f"{rate}%")

        st.markdown("---")

        st.subheader("Dataset Preview")

        st.dataframe(df.head(10), use_container_width=True)

        st.markdown("---")

        st.subheader("Missing Values")

        miss = pd.DataFrame({
            "Column": df.columns,
            "Missing": df.isnull().sum().values
        })

        st.dataframe(miss, use_container_width=True)

        st.markdown("---")

        if "Exited" in df.columns:

            st.subheader("Churn Distribution")

            fig = px.pie(
                df,
                names="Exited",
                title="Stay vs Churn"
            )

            st.plotly_chart(fig, use_container_width=True)

        if "Age" in df.columns:

            st.subheader("Age Distribution")

            fig = px.histogram(
                df,
                x="Age",
                nbins=30
            )

            st.plotly_chart(fig, use_container_width=True)

        if "Geography" in df.columns:

            st.subheader("Customers by Geography")

            geo = df["Geography"].value_counts()

            fig = px.bar(
                x=geo.index,
                y=geo.values,
                labels={
                    "x":"Country",
                    "y":"Customers"
                }
            )

            st.plotly_chart(fig, use_container_width=True)
            # ============================================================
# PREDICT CUSTOMER PAGE
# ============================================================

elif page == "🤖 Predict Customer":

    st.title("🤖 Predict Customer Churn")

    credit = st.number_input("Credit Score", 300, 900, 650)

    geography = st.selectbox(
        "Geography",
        ["France", "Germany", "Spain"]
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    age = st.number_input(
        "Age",
        18,
        100,
        35
    )

    tenure = st.slider(
        "Tenure",
        0,
        10,
        5
    )

    balance = st.number_input(
        "Balance",
        value=50000.0
    )

    products = st.selectbox(
        "Number of Products",
        [1,2,3,4]
    )

    card = st.selectbox(
        "Has Credit Card",
        [0,1]
    )

    active = st.selectbox(
        "Is Active Member",
        [0,1]
    )

    salary = st.number_input(
        "Estimated Salary",
        value=50000.0
    )

    if st.button("Predict"):

        sample = pd.DataFrame({

            "CreditScore":[credit],

            "Geography":[geography],

            "Gender":[gender],

            "Age":[age],

            "Tenure":[tenure],

            "Balance":[balance],

            "NumOfProducts":[products],

            "HasCrCard":[card],

            "IsActiveMember":[active],

            "EstimatedSalary":[salary]

        })

        pred = model.predict(sample)[0]

        prob = model.predict_proba(sample)[0]

        if pred == 1:

            st.error("❌ Customer is likely to Churn")

        else:

            st.success("✅ Customer will Stay")

        st.progress(float(max(prob)))

        st.write(
            "Prediction Confidence:",
            round(max(prob)*100,2),
            "%"
        )

# ============================================================
# ABOUT PAGE
# ============================================================

elif page == "ℹ About":

    st.title("ℹ About Project")

    st.markdown("""
## Customer Churn Prediction

This project predicts whether a customer is likely to leave the bank.

### Machine Learning Algorithm
- Random Forest Classifier

### Technologies Used
- Python
- Pandas
- Scikit-Learn
- Streamlit
- Plotly

### Dataset
- 10,000 Customers
- Banking Dataset

### Features Used
- Credit Score
- Geography
- Gender
- Age
- Tenure
- Balance
- Number of Products
- Credit Card
- Active Member
- Estimated Salary

### Internship Project
Customer Churn Prediction using Machine Learning.
""")