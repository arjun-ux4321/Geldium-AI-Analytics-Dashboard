import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# Load dataset

data = pd.read_csv("data/customers.csv")

FEATURES = [
    "previous_missed_payments",
    "credit_utilization",
    "monthly_income",
    "outstanding_debt",
    "payment_history_score"
]

X = data[FEATURES]
y = data["delinquent"]

print("Total customers:", len(data))

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Build model pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic", LogisticRegression(max_iter=1000))
])

# Train
model.fit(X_train, y_train)


# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Evaluation
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, probabilities)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC-AUC:", roc_auc)

print(classification_report(y_test, predictions))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/logistic_model.pkl")

# Save evaluation results
import json

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC-AUC": roc_auc
}

with open("models/evaluation.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Model and evaluation results saved successfully!")

# MODEL EVALUATION SECTION

st.header("Model Evaluation")

import json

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
    st.warning("Evaluation file not found. Please train the model first.")
