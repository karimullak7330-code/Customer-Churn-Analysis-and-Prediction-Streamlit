# Customer Churn Analysis and Prediction

A Streamlit academic project for exploring customer churn, training classification models, comparing evaluation metrics, and predicting churn for an individual customer.

## Project structure

```text
customer_churn_streamlit/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── telco_customer_churn.csv
├── models/
└── src/
    ├── __init__.py
    ├── data.py
    ├── model.py
    └── reporting.py
```

## Dataset guidance

The app expects a CSV dataset with:
- One row per customer.
- A target column named exactly `Churn`.
- Target values `Yes` and `No` (or `1` and `0`).
- One or more predictor columns such as tenure, monthly charges, contract, payment method, internet service, and support services.

A commonly used public learning dataset is the IBM Telco Customer Churn dataset. Search for **IBM Telco Customer Churn CSV** on Kaggle or IBM sample-data repositories and check its licence/terms before reuse. The original dataset commonly has a `Churn` target. If your file uses a different target header, rename it to `Churn` before upload. Remove customer IDs if they are only identifiers and not useful predictive features.

### Important data preparation note
Some Telco CSV versions store `TotalCharges` as text and may contain blank strings. Convert that column to numeric and replace invalid blanks with missing values before training, for example:

```python
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
```

The app imputes missing numeric and categorical values inside the model pipeline. It does not automatically remove ID columns or infer an incorrectly named target column.

## Setup (Windows)

1. Install Python 3.10 or newer.
2. Extract the ZIP file.
3. Open Command Prompt in the project folder.
4. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

5. Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

6. Put your dataset at `data/telco_customer_churn.csv`, or upload the CSV through the app sidebar.
7. Start Streamlit:

```bash
streamlit run app.py
```

The app will open in your browser, usually at `http://localhost:8501`.

## Setup (macOS/Linux)

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## How to use

1. Upload your churn CSV in the sidebar, or use the included demo dataset if supplied.
2. Check the Overview tab for customer counts and churn rate.
3. Use Exploratory Analysis to inspect numeric and categorical features.
4. Open Model Training and click **Train models**.
5. Compare Logistic Regression, Random Forest, and Gradient Boosting using accuracy, precision, recall, and F1-score.
6. Open Predict Churn and enter a customer profile to obtain a churn estimate.
7. Optionally save the best model to `models/best_churn_model.joblib`.

## Methodology

1. Data loading and validation.
2. Missing-value imputation and categorical one-hot encoding.
3. Exploratory analysis and visualization.
4. Train/test split with stratification.
5. Classification model training and comparison.
6. Evaluation using accuracy, precision, recall, and F1-score.
7. Individual customer churn prediction.

## Notes for your internship report/viva

Describe only the dataset, algorithms, experiments, dashboard, and results you actually used. Do not copy example metrics from tutorials. Model scores depend on the dataset and train/test split. The app's interactive visualizations are dashboard outputs; the trained model and prediction results are additional project outputs.

This is an educational decision-support prototype, not a production customer-scoring service. Avoid uploading personally identifiable customer information to a public deployment.
