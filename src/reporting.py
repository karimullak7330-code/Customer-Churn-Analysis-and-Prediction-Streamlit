def build_summary(df):
    total = len(df)
    churned = int((df["Churn"].astype(str).str.strip() == "Yes").sum())
    retained = total - churned
    rate = (churned / total * 100) if total else 0.0
    return {"total": total, "churned": churned, "retained": retained, "rate": rate}
