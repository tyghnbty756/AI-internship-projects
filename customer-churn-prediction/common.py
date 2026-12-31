import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def gauge(p, title, limit):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%"}, title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "crimson" if p >= limit else "seagreen"}}))
    st.plotly_chart(fig.update_layout(height=300))


def performance(rep, names, default):
    y, p = rep["y"], rep["p"]
    t = st.slider("Decision threshold", 0.05, 0.95, float(default))
    tn, fp, fn, tp = confusion_matrix(y, p >= t).ravel()
    values = {"Accuracy": (tp + tn) / len(y), "Precision": tp / max(tp + fp, 1),
              "Recall": tp / (tp + fn), "ROC-AUC": roc_auc_score(y, p)}
    for col, (k, v) in zip(st.columns(4), values.items()):
        col.metric(k, f"{v:.3f}")
    left, right = st.columns(2)
    left.plotly_chart(px.imshow(np.array([[tn, fp], [fn, tp]]), x=names, y=names, text_auto=True,
                                labels={"x": "Predicted", "y": "Actual"}, title="Confusion matrix"))
    fpr, tpr, _ = roc_curve(y, p)
    right.plotly_chart(px.line(x=fpr, y=tpr, title="ROC curve",
                               labels={"x": "False positive rate", "y": "True positive rate"}))
    st.subheader("Model comparison (cross-validation)")
    st.dataframe(rep["table"])
