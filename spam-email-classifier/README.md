# Spam Email Classifier
Classifies emails as spam or not spam, with a Streamlit web app.

## Run
```bash
python -m pip install -r requirements.txt
python train.py        # downloads the data on first run
python -m streamlit run app.py
```

## Method
TF-IDF features from words and word pairs. Naive Bayes, Logistic Regression and a calibrated Linear SVM are tuned with 3-fold grid search.

## Result
Linear SVM on 6,099 held-out emails: 99.2% accuracy, spam precision 0.991, recall 0.993.

![Confusion matrix](confusion_matrix.png)

## Data
[Enron-Spam](https://github.com/MWiechmann/enron_spam_data) (Metsis et al., 2006). The emails are old, so accuracy on today's email is likely to be lower.

## Dashboard
Multi-tab Streamlit app with interactive charts, bulk CSV scoring and an adjustable decision threshold.
It also shows which words drove each spam decision.
