
# Geldium AI Analytics Dashboard

## Project Overview
Geldium AI Analytics Dashboard is a machine-learning-based application designed to analyze customer financial data and predict the likelihood of payment delinquency.

## Machine Learning Algorithm
Logistic Regression

## Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- SQLite

## Dataset
The project uses 1,000 synthetically generated customer records for academic demonstration.

## Main Features
- Customer data analytics
- Customer delinquency prediction
- High-risk and low-risk classification
- Model evaluation
- Confusion matrix
- ROC curve
- Feature correlation heatmap
- Bulk CSV prediction
- CSV data validation
- Prediction history
- Customer search and filtering
- Data visualization
- CSV download

## Dataset Features
- Previous missed payments
- Credit utilization
- Monthly income
- Outstanding debt
- Payment history score

## Model Evaluation
- Accuracy: 80.50%
- Precision: 83.33%
- Recall: 89.93%
- F1 Score: 86.51%
- ROC-AUC: 85.38%

These results are based on the synthetic demonstration dataset and do not establish real-world lending performance.

## How to Run the Project

1. Install Python.
2. Open the project folder in VS Code.
3. Open the terminal.
4. Install dependencies:

   `python -m pip install -r requirements.txt`

5. Run the application:

   `python -m streamlit run app.py`

6. Open the local URL displayed in the terminal.

## Project Limitation
This project uses synthetic data for academic demonstration. Predictions should not be used for actual banking or lending decisions.
