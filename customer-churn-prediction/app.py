"""Run churn.py first, then: python -m streamlit run app.py"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import gauge, performance
from features import add_features

HERE = Path(__file__).parent
st.set_page_config(page_title="Retention Hub", page_icon="📊", layout="wide")
st.title("📊 Customer Retention Hub")
if not (HERE / "report.joblib").exists():
    st.error("Run churn.py first.")
    st.stop()


@st.cache_resource
def load():
    return joblib.load(HERE / "model.joblib"), joblib.load(HERE / "report.joblib")


saved, rep = load()
model, limit = saved["model"], saved["threshold"]
full = pd.read_csv(HERE / "data" / "churn.csv")
raw = full.drop(columns=["customerID", "Churn"])


def risk(df):
    return model.predict_proba(add_features(df))[:, 1]


overview, one, bulk, perf = st.tabs(["Overview", "Predict and retain", "Bulk scoring", "Performance"])

with overview:
    lost = full["Churn"] == "Yes"
    a, b, c = st.columns(3)
    a.metric("Customers", f"{len(full):,}")
    b.metric("Churn rate", f"{lost.mean():.1%}")
    c.metric("Monthly charges lost", f"{full.loc[lost, 'MonthlyCharges'].sum():,.0f}")
    by = st.selectbox("Break down churn by", ["Contract", "InternetService", "PaymentMethod", "TechSupport"])
    rates = lost.groupby(full[by]).mean().reset_index()
    st.plotly_chart(px.bar(rates, x=by, y="Churn", title=f"Churn rate by {by}"))
    st.plotly_chart(px.histogram(full, x="tenure", color="Churn", barmode="overlay",
                                 title="Months as a customer"))
    st.plotly_chart(px.bar(rep["importance"][::-1], orientation="h", title="What the model relies on"))

with one:
    row, cols = {}, st.columns(3)
    for i, name in enumerate(c for c in raw if c != "TotalCharges"):
        box = cols[i % 3]
        if name == "tenure":
            row[name] = box.slider("Months as a customer", 0, 72, 12)
        elif name == "MonthlyCharges":
            row[name] = box.slider("Monthly charges", 18, 120, 70)
        elif name == "SeniorCitizen":
            row[name] = int(box.checkbox("Senior citizen"))
        else:
            options = sorted(raw[name].unique())
            row[name] = box.selectbox(name, options, index=options.index(saved["defaults"][name]))
    for name, value in row.items():
        if value == "No internet service" and row["InternetService"] != "No":
            row[name] = "No"
    if row["InternetService"] == "No":
        for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                     "TechSupport", "StreamingTV", "StreamingMovies"]:
            row[name] = "No internet service"
    if row["PhoneService"] == "No":
        row["MultipleLines"] = "No phone service"
    row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
    p = risk(pd.DataFrame([row]))[0]
    gauge(p, "Churn risk", limit)

    actions = {"One-year contract": {"Contract": "One year"},
               "Two-year contract": {"Contract": "Two year"},
               "Automatic payment": {"PaymentMethod": "Bank transfer (automatic)"},
               "10% discount": {"MonthlyCharges": row["MonthlyCharges"] * 0.9}}
    if row["InternetService"] != "No":
        actions |= {"Add tech support": {"TechSupport": "Yes"},
                    "Add online security": {"OnlineSecurity": "Yes"}}
    trials = pd.DataFrame([{**row, **change} for change in actions.values()])
    result = pd.DataFrame({"action": list(actions), "risk change (points)": (risk(trials) - p) * 100})
    st.plotly_chart(px.bar(result.sort_values("risk change (points)"), x="risk change (points)",
                           y="action", orientation="h", title="What-if: effect of each retention action"))
    st.caption("Model estimates based on patterns in past data, not proof that an action causes the change.")

with bulk:
    file = st.file_uploader("Customer CSV (same columns as data/churn.csv)", type="csv")
    sample = st.toggle("Use the sample data")
    if file or sample:
        try:
            data = pd.read_csv(file) if file else full.copy()
            data["risk"] = risk(data)
            data["band"] = np.select([data["risk"] >= 0.6, data["risk"] >= limit], ["High", "Medium"], "Low")
            st.metric("Expected monthly charges at risk", f"{(data['risk'] * data['MonthlyCharges']).sum():,.0f}")
            st.plotly_chart(px.pie(data, names="band", title="Risk bands"))
            data = data.sort_values("risk", ascending=False)
            st.dataframe(data.head(500))
            st.download_button("Download all scores", data.to_csv(index=False), "scores.csv")
        except (KeyError, ValueError) as err:
            st.error(f"Column problem: {err}")

with perf:
    performance(rep, ["stayed", "churned"], round(limit, 2))
