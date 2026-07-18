# Customer Churn Prediction

## 📌 Project Description

This project predicts whether a customer is likely to leave a bank (customer churn) using Machine Learning. It helps businesses identify customers who may leave so they can improve customer retention.

## 🚀 Features

- Upload customer data (CSV)
- Predict customer churn
- View dataset preview
- Display prediction results
- Download prediction results
- Interactive Streamlit dashboard

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Plotly

## 🤖 Machine Learning Algorithm

- Random Forest Classifier

## 📂 Project Structure

```
Customer_Churn_Prediction/
│── app.py
│── train_model.py
│── churn_model.pkl
│── requirements.txt
│── README.md
│── archive/
│    └── Churn_Modelling.csv
```

## ▶️ How to Run

### 1. Install the required libraries

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train_model.py
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

## 📊 Dataset

The dataset used is **Churn_Modelling.csv**.

If the dataset is not included in this repository because of file size limitations, download it from Kaggle:

https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling

Place the dataset inside the **archive** folder before running the project.

## 🎯 Project Outcome

The model predicts whether a customer is likely to churn based on customer information such as age, balance, credit score, tenure, number of products, and other features.

## 👨‍💻 Internship

CodSoft Machine Learning Internship
