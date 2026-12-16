from pathlib import Path
import pandas as pd

REQUIRED_TARGET = "Churn"

def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Demo dataset not found at {path}. Keep data/telco_customer_churn.csv in the project folder."
        )
    return pd.read_csv(path)

def validate_dataset(df: pd.DataFrame):
    if df is None or df.empty:
        return False, "The CSV file is empty."
    if REQUIRED_TARGET not in df.columns:
        return False, "Target column 'Churn' was not found. Rename your target column to 'Churn'."
    if len(df.columns) < 2:
        return False, "Dataset must contain at least one feature column and the Churn target."
    return True, "Dataset looks valid."

def prepare_features(df: pd.DataFrame):
    """Separate predictors and target without fitting transformations."""
    valid, message = validate_dataset(df)
    if not valid:
        raise ValueError(message)
    return df.drop(columns=[REQUIRED_TARGET]), df[REQUIRED_TARGET]
