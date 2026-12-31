# Customer Churn Prediction
Predicts which telecom customers are likely to leave, with a Streamlit web app.

## Run
```bash
python -m pip install -r requirements.txt
python churn.py
python -m streamlit run app.py
```

## Method
Engineered features (number of services, average charge, new-customer flag). Logistic Regression, Random Forest and Gradient Boosting are tuned with 5-fold grid search, and the decision threshold is chosen on training data.

## Result
Gradient Boosting on the test set: ROC-AUC 0.84, finding 74% of churners with 55% precision. The main factors are contract type, tenure and internet service. These are associations, not proof of cause.

![ROC curve](roc_curve.png)
![Key factors](key_factors.png)

## Data
[IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d).

## Dashboard
Multi-tab Streamlit app with interactive charts, bulk CSV scoring and an adjustable decision threshold.
It also simulates retention actions for a customer (model estimates, not causal effects).
