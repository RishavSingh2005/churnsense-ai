"""Stage 2 - Feature engineering (domain-driven)."""
import numpy as np, pandas as pd
SERVICES = ["PhoneService","MultipleLines","OnlineSecurity","OnlineBackup",
            "DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]

DERIVED = ["n_services","avg_charge_per_month","charge_drift","tenure_bucket","is_new",
           "auto_pay","no_support_fiber","value_per_service"]

def engineer(df):
    df = df.copy()
    svc = [c for c in SERVICES if c in df]
    df["n_services"] = sum((df[c]=="Yes").astype(int) for c in svc)
    df["avg_charge_per_month"] = df["TotalCharges"]/(df["tenure"].replace(0,1))
    df["charge_drift"] = df["MonthlyCharges"] - df["avg_charge_per_month"]   # price increase signal
    df["tenure_bucket"] = pd.cut(df["tenure"],[-1,6,12,24,48,100],
                                 labels=["0-6m","6-12m","1-2y","2-4y","4y+"]).astype(str)
    df["is_new"] = (df["tenure"]<=6).astype(int)
    df["auto_pay"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    df["no_support_fiber"] = ((df.get("InternetService")=="Fiber optic") &
                              (df.get("TechSupport")!="Yes")).astype(int)
    df["value_per_service"] = df["MonthlyCharges"]/(df["n_services"]+1)
    return df

def split_xy(df, target="Churn"):
    return df.drop(columns=[target]), df[target]
