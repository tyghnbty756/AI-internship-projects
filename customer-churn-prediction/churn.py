"""Churn prediction: feature engineering, grid search and threshold tuning."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, classification_report,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import add_features

HERE = Path(__file__).parent
raw = pd.read_csv(HERE / "data" / "churn.csv").drop(columns="customerID")
y = (raw.pop("Churn") == "Yes").astype(int)
X = add_features(raw)
num = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "NumServices", "AvgCharge", "IsNew"]
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [c for c in X if c not in num]),
])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

grid = [
    {"clf": [LogisticRegression(max_iter=2000)], "clf__C": [0.1, 1, 10]},
    {"clf": [RandomForestClassifier(n_estimators=300, random_state=42)], "clf__min_samples_leaf": [5, 10, 20]},
    {"clf": [HistGradientBoostingClassifier(random_state=42)],
     "clf__learning_rate": [0.03, 0.1], "clf__max_depth": [2, 3]},
]
pipe = Pipeline([("prep", prep), ("clf", LogisticRegression())])
search = GridSearchCV(pipe, grid, cv=5, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
res = pd.DataFrame(search.cv_results_)
res["model"] = [type(c).__name__ for c in res["param_clf"]]
table = res.groupby("model")["mean_test_score"].max().sort_values(ascending=False)
table.to_csv(HERE / "model_comparison.csv")
print(table.round(4).to_string())
model = search.best_estimator_

# Pick the decision threshold on training data only
oof = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]
precision, recall, thresholds = precision_recall_curve(y_train, oof)
f1 = 2 * precision * recall / (precision + recall + 1e-9)
threshold = float(thresholds[f1[:-1].argmax()])

proba = model.predict_proba(X_test)[:, 1]
print(f"Threshold {threshold:.3f}, test ROC-AUC {roc_auc_score(y_test, proba):.4f}")
print(classification_report(y_test, proba >= threshold, target_names=["stayed", "churned"]))

RocCurveDisplay.from_predictions(y_test, proba)
plt.savefig(HERE / "roc_curve.png", dpi=120, bbox_inches="tight")
plt.close()
imp = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42)
top = pd.Series(imp.importances_mean, index=X.columns).nlargest(8)
print(top.round(4).to_string())
top[::-1].plot.barh(title="Top factors behind churn predictions")
plt.savefig(HERE / "key_factors.png", dpi=120, bbox_inches="tight")

defaults = raw.mode().iloc[0].to_dict()
joblib.dump({"model": model, "threshold": threshold, "defaults": defaults}, HERE / "model.joblib")
joblib.dump({"y": y_test.to_numpy(), "p": proba, "table": table, "importance": top}, HERE / "report.joblib")
