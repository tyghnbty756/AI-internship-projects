"""Spam classifier: TF-IDF (words + word pairs), 3 algorithms, grid search."""
from pathlib import Path
from tempfile import mkdtemp
from urllib.request import urlretrieve

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

HERE = Path(__file__).parent
DATA = HERE / "enron_spam_data.zip"
if not DATA.exists():
    urlretrieve("https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip", DATA)

df = pd.read_csv(DATA)
df["text"] = df["Subject"].fillna("") + " " + df["Message"].fillna("")
df = df.drop_duplicates(subset="text")
y = (df["Spam/Ham"] == "spam").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], y, test_size=0.2, stratify=y, random_state=42)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3,
                              max_features=50000, sublinear_tf=True)),
    ("clf", MultinomialNB()),
], memory=mkdtemp())
grid = [
    {"clf": [MultinomialNB()], "clf__alpha": [0.1, 1]},
    {"clf": [LogisticRegression(max_iter=2000)], "clf__C": [1, 10]},
    {"clf": [CalibratedClassifierCV(LinearSVC(), cv=3)], "clf__estimator__C": [0.5, 1, 2]},
]
search = GridSearchCV(pipe, grid, cv=3, scoring="f1", n_jobs=-1).fit(X_train, y_train)

res = pd.DataFrame(search.cv_results_)
res["model"] = [type(c).__name__.replace("CalibratedClassifierCV", "LinearSVM") for c in res["param_clf"]]
table = res.groupby("model")["mean_test_score"].max().sort_values(ascending=False)
table.to_csv(HERE / "model_comparison.csv")
print(table.round(4).to_string())

model = search.best_estimator_
model.memory = None
pred = model.predict(X_test)
print(classification_report(y_test, pred, target_names=["ham", "spam"], digits=4))
pd.DataFrame({"actual": y_test, "predicted": pred, "text": X_test.str[:300]})[pred != y_test].to_csv(
    HERE / "errors.csv", index=False)
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["ham", "spam"], cmap="Blues")
plt.savefig(HERE / "confusion_matrix.png", dpi=120, bbox_inches="tight")
joblib.dump(model, HERE / "model.joblib")
joblib.dump({"y": y_test.to_numpy(), "p": model.predict_proba(X_test)[:, 1], "table": table}, HERE / "report.joblib")
