from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

def _make_pipeline(X, classifier):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", num_pipe, numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", cat_pipe, categorical))
    preprocess = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])

def train_models(df, test_size=0.2, random_state=42):
    data = df.copy()
    data["Churn"] = data["Churn"].astype(str).str.strip().replace({
        "1": "Yes", "0": "No", "True": "Yes", "False": "No"
    })
    data = data[data["Churn"].isin(["Yes", "No"])]
    X = data.drop(columns=["Churn"])
    y = data["Churn"]
    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("Churn must have Yes and No classes, with at least two records in each class.")
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=random_state,
                                                 class_weight="balanced", min_samples_leaf=2),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state)
    }
    fitted, rows = {}, []
    for name, classifier in candidates.items():
        pipe = _make_pipeline(X_train, classifier)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        fitted[name] = pipe
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, pos_label="Yes", zero_division=0),
            "Recall": recall_score(y_test, pred, pos_label="Yes", zero_division=0),
            "F1-score": f1_score(y_test, pred, pos_label="Yes", zero_division=0)
        })
    results = pd.DataFrame(rows).sort_values("F1-score", ascending=False).reset_index(drop=True)
    return results, fitted, X_test, y_test, None

def predict_customer(model, values, columns):
    row = pd.DataFrame([{col: values[col] for col in columns}])
    prediction = str(model.predict(row)[0])
    probability = 0.0
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        if "Yes" in classes:
            probability = float(model.predict_proba(row)[0][classes.index("Yes")])
    return prediction, probability

def save_model(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

def load_model(path: Path):
    return joblib.load(path)
