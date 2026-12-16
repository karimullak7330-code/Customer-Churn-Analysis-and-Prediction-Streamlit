"""Generate a clearly synthetic demo dataset for testing the application."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1200
tenure = rng.integers(0, 73, n)
monthly = np.round(rng.uniform(20, 120, n), 2)
contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.50, 0.15])
payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n)
support = rng.choice(["Yes", "No"], n, p=[0.35, 0.65])
logit = -1.0 + (contract == "Month-to-month") * 1.1 - (contract == "Two year") * 1.0
logit += (tenure < 12) * 0.9 + (monthly > 85) * 0.35 + (support == "No") * 0.45
prob = 1 / (1 + np.exp(-logit))
churn = np.where(rng.random(n) < prob, "Yes", "No")
df = pd.DataFrame({
    "customerID": [f"DEMO{i:05d}" for i in range(n)],
    "gender": rng.choice(["Female", "Male"], n),
    "SeniorCitizen": rng.integers(0, 2, n),
    "tenure": tenure,
    "MonthlyCharges": monthly,
    "Contract": contract,
    "InternetService": internet,
    "PaymentMethod": payment,
    "TechSupport": support,
    "Churn": churn
})
out = Path("data")
out.mkdir(exist_ok=True)
df.to_csv(out / "telco_customer_churn.csv", index=False)
print(f"Created {len(df)} synthetic demo rows at data/telco_customer_churn.csv")
