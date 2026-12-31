"""Run train.py first, then: python -m streamlit run app.py"""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import gauge, performance

HERE = Path(__file__).parent
st.set_page_config(page_title="Spam Shield", page_icon="🛡️", layout="wide")
st.title("🛡️ Spam Shield")
if not (HERE / "report.joblib").exists():
    st.error("Run train.py first.")
    st.stop()


@st.cache_resource
def load():
    return joblib.load(HERE / "model.joblib"), joblib.load(HERE / "report.joblib")


model, rep = load()
vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
words = vec.get_feature_names_out()
if hasattr(clf, "calibrated_classifiers_"):
    weights = np.mean([c.estimator.coef_[0] for c in clf.calibrated_classifiers_], axis=0)
elif hasattr(clf, "coef_"):
    weights = clf.coef_[0]
else:
    weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]

check, batch, perf, insight = st.tabs(["Check email", "Bulk scan", "Performance", "Insights"])

with check:
    samples = {"Write my own": "",
               "Sample spam": "Congratulations! You WON a $1000 prize. Click http://claim.now today!!!",
               "Sample normal": "Hi team, the meeting moved to 3pm. Please send the report before then."}
    text = st.text_area("Email text", samples[st.selectbox("Start from", samples)], height=180)
    if text.strip():
        p = model.predict_proba([text])[0, 1]
        left, right = st.columns(2)
        with left:
            gauge(p, "Spam probability", 0.5)
            (st.error if p >= 0.5 else st.success)("Spam" if p >= 0.5 else "Not spam")
        x = vec.transform([text])
        idx = x.indices
        why = pd.DataFrame({"term": words[idx], "effect": x.data * weights[idx]})
        why = why.sort_values("effect", key=abs, ascending=False).head(12)
        why["points to"] = np.where(why["effect"] > 0, "spam", "not spam")
        right.plotly_chart(px.bar(why, x="effect", y="term", color="points to", orientation="h",
                                  color_discrete_map={"spam": "crimson", "not spam": "seagreen"},
                                  title="Why: words that influenced the result"))
        st.caption(f"Extra clues: {len(re.findall(r'https?://|www[.]', text))} links, "
                   f"{text.count('!')} exclamation marks, {len(re.findall(r'[$₹£€]', text))} money symbols")

with batch:
    file = st.file_uploader("CSV with a 'text' column", type="csv")
    if file:
        data = pd.read_csv(file)
        if "text" not in data:
            st.error("No 'text' column found.")
        else:
            data["spam_probability"] = model.predict_proba(data["text"].fillna(""))[:, 1]
            st.metric("Flagged as spam", int((data["spam_probability"] >= 0.5).sum()))
            st.dataframe(data.sort_values("spam_probability", ascending=False))
            st.download_button("Download results", data.to_csv(index=False), "scanned.csv")

with perf:
    performance(rep, ["ham", "spam"], 0.5)

with insight:
    order = weights.argsort()
    for col, ids, title in zip(st.columns(2), [order[-20:], order[:20][::-1]],
                               ["Strongest spam signals", "Strongest normal-mail signals"]):
        col.plotly_chart(px.bar(x=np.abs(weights[ids]), y=words[ids], orientation="h",
                                title=title, labels={"x": "weight", "y": ""}, height=550))
