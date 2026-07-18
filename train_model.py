import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("archive/Churn_Modelling.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# -----------------------------
# Drop unnecessary columns
# -----------------------------
drop_cols = ["RowNumber", "CustomerId", "Surname"]
df = df.drop(columns=drop_cols)

# -----------------------------
# Features and Target
# -----------------------------
X = df.drop("Exited", axis=1)
y = df["Exited"]

# -----------------------------
# Numerical & Categorical Columns
# -----------------------------
numerical_cols = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
]

categorical_cols = [
    "Geography",
    "Gender",
    "HasCrCard",
    "IsActiveMember",
]

# -----------------------------
# Preprocessing
# -----------------------------
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)

# -----------------------------
# Model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", model),
    ]
)

# -----------------------------
# Train/Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# -----------------------------
# Train Model
# -----------------------------
print("\nTraining model...")
pipeline.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

# -----------------------------
# Evaluation
# -----------------------------
print("\n========== MODEL PERFORMANCE ==========")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall   :", round(recall_score(y_test, y_pred), 4))
print("F1 Score :", round(f1_score(y_test, y_pred), 4))
print("ROC AUC  :", round(roc_auc_score(y_test, y_prob), 4))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(pipeline, "churn_model.pkl")

print("\nModel saved successfully as 'churn_model.pkl'")