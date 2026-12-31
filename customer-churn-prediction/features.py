import pandas as pd

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def add_features(df):
    """Feature engineering shared by training and the web app."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["NumServices"] = (df[SERVICES] == "Yes").sum(axis=1)
    df["AvgCharge"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["IsNew"] = (df["tenure"] <= 12).astype(int)
    return df
