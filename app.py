import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from src.data import load_dataset, validate_dataset, prepare_features
from src.model import train_models, predict_customer, save_model, load_model
from src.reporting import build_summary

st.set_page_config(page_title="Customer Churn Analysis & Prediction", page_icon="📊", layout="wide")
st.title("📊 Customer Churn Analysis and Prediction")
st.caption("Explore customer behaviour, understand churn patterns, and estimate churn risk.")

TARGET = "Churn"
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload customer churn CSV", type=["csv"])
    use_demo = st.toggle("Use included demo dataset", value=not bool(uploaded))
    st.caption("Expected target column: Churn (Yes/No or 1/0).")
    st.divider()
    st.header("Model settings")
    test_size = st.slider("Test data (%)", 10, 40, 20, 5)
    random_state = st.number_input("Random seed", min_value=1, max_value=9999, value=42)

try:
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        source_label = uploaded.name
    elif use_demo:
        df = load_dataset(DATA_DIR / "telco_customer_churn.csv")
        source_label = "Included demo dataset"
    else:
        st.info("Upload a CSV file or enable the demo dataset in the sidebar.")
        st.stop()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

valid, message = validate_dataset(df)
if not valid:
    st.error(message)
    st.stop()

st.success(f"Loaded {len(df):,} rows from {source_label}.")
df = df.copy()
df[TARGET] = df[TARGET].astype(str).str.strip().replace({"1": "Yes", "0": "No", "True": "Yes", "False": "No"})
df = df[df[TARGET].isin(["Yes", "No"])]
if df.empty or df[TARGET].nunique() < 2:
    st.error("The Churn column must contain both Yes and No examples.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Exploratory Analysis", "Model Training", "Predict Churn", "Dataset"]
)

with tab1:
    st.subheader("Business overview")
    summary = build_summary(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{summary['total']:,}")
    c2.metric("Churned customers", f"{summary['churned']:,}")
    c3.metric("Retained customers", f"{summary['retained']:,}")
    c4.metric("Churn rate", f"{summary['rate']:.1f}%")
    left, right = st.columns(2)
    with left:
        counts = df[TARGET].value_counts().rename_axis("Churn").reset_index(name="Customers")
        st.plotly_chart(px.pie(counts, names="Churn", values="Customers", hole=0.45,
                               title="Customer churn distribution"), use_container_width=True)
    with right:
        if "Contract" in df.columns:
            contract = df.groupby(["Contract", TARGET]).size().reset_index(name="Customers")
            st.plotly_chart(px.bar(contract, x="Contract", y="Customers", color=TARGET,
                                   barmode="group", title="Churn by contract type"), use_container_width=True)
        else:
            st.info("Add a Contract column to view churn by contract type.")
    st.markdown("**Interpretation:** Use these summary figures to understand the scale of customer churn. "
                "Investigate the segments with higher churn before proposing retention actions.")

with tab2:
    st.subheader("Exploratory data analysis")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in df.columns if c != TARGET and c not in numeric_cols]
    col1, col2 = st.columns(2)
    with col1:
        if numeric_cols:
            chosen_num = st.selectbox("Choose a numeric feature", numeric_cols)
            st.plotly_chart(px.histogram(df, x=chosen_num, color=TARGET, marginal="box",
                                         title=f"{chosen_num} distribution by churn"), use_container_width=True)
        else:
            st.info("No numeric columns found.")
    with col2:
        if categorical_cols:
            chosen_cat = st.selectbox("Choose a category", categorical_cols)
            cat_data = df.groupby([chosen_cat, TARGET], dropna=False).size().reset_index(name="Customers")
            st.plotly_chart(px.bar(cat_data, x=chosen_cat, y="Customers", color=TARGET,
                                   barmode="group", title=f"Churn by {chosen_cat}"), use_container_width=True)
        else:
            st.info("No categorical columns found.")
    if numeric_cols:
        corr = df[numeric_cols].corr(numeric_only=True)
        st.plotly_chart(px.imshow(corr, text_auto=".2f", aspect="auto",
                                  title="Numeric feature correlation"), use_container_width=True)

with tab3:
    st.subheader("Train and compare machine-learning models")
    st.write("Models are trained on the uploaded/current dataset. Categorical columns are one-hot encoded "
             "and missing values are imputed inside a preprocessing pipeline.")
    if st.button("Train models", type="primary"):
        with st.spinner("Training models..."):
            try:
                results, fitted, X_test, y_test, preprocessor = train_models(
                    df, test_size=test_size / 100, random_state=int(random_state)
                )
                st.session_state["model_results"] = results
                st.session_state["fitted_models"] = fitted
                st.session_state["preprocessor"] = preprocessor
                st.session_state["feature_columns"] = [c for c in df.columns if c != TARGET]
                st.session_state["training_frame"] = df.drop(columns=[TARGET])
                st.session_state["target_name"] = TARGET
                st.session_state["best_model_name"] = results.iloc[0]["Model"]
                st.session_state["best_model"] = fitted[results.iloc[0]["Model"]]
                st.session_state["trained"] = True
            except Exception as exc:
                st.error(f"Training failed: {exc}")

    if "model_results" in st.session_state:
        st.dataframe(st.session_state["model_results"].style.format({
            "Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"
        }), use_container_width=True, hide_index=True)
        best = st.session_state["best_model_name"]
        st.success(f"Best model by F1-score: {best}")
        st.caption("Metrics are calculated on a held-out test set. Results depend on the dataset and split.")
        if st.button("Save best model"):
            save_model(st.session_state["best_model"], Path("models/best_churn_model.joblib"))
            st.success("Saved to models/best_churn_model.joblib")

with tab4:
    st.subheader("Single-customer churn prediction")
    if "trained" not in st.session_state:
        st.info("Train the models first in the Model Training tab.")
    else:
        model = st.session_state["best_model"]
        training_frame = st.session_state["training_frame"]
        with st.form("prediction_form"):
            values = {}
            cols = st.columns(2)
            for i, col in enumerate(training_frame.columns):
                series = training_frame[col]
                with cols[i % 2]:
                    if pd.api.types.is_numeric_dtype(series):
                        median = float(series.median()) if series.notna().any() else 0.0
                        values[col] = st.number_input(col, value=median)
                    else:
                        options = sorted(series.dropna().astype(str).unique().tolist())
                        if not options:
                            options = ["Unknown"]
                        values[col] = st.selectbox(col, options)
            submitted = st.form_submit_button("Predict churn", type="primary")
        if submitted:
            try:
                prediction, probability = predict_customer(model, values, list(training_frame.columns))
                if prediction == "Yes":
                    st.error(f"Prediction: Likely to churn — estimated probability {probability:.1%}")
                else:
                    st.success(f"Prediction: Likely to stay — estimated churn probability {probability:.1%}")
                st.caption("This is a model estimate, not a certainty. Use it as decision support, not as the sole basis for customer treatment.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

with tab5:
    st.subheader("Dataset preview")
    st.write(f"Rows: {len(df):,} | Columns: {len(df.columns):,}")
    st.dataframe(df.head(100), use_container_width=True)
    missing = df.isna().sum().reset_index()
    missing.columns = ["Column", "Missing values"]
    st.markdown("**Missing values by column**")
    st.dataframe(missing, use_container_width=True, hide_index=True)
    st.download_button("Download current dataset as CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="customer_churn_dataset.csv", mime="text/csv")

st.divider()
st.caption("Academic project demonstration. Validate the data, interpret metrics carefully, and document the actual dataset and experiments used.")
