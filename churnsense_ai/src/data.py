"""Stage 1 - Data engineering: ingest, validate, clean."""
import os, pandas as pd, numpy as np
from src.utils import log

def load_raw(cfg):
    p = cfg["data"]["raw_path"]
    if not os.path.exists(p):
        log.info("Downloading Telco churn dataset...")
        try:
            pd.read_csv(cfg["data"]["url"]).to_csv(p, index=False)
        except Exception as e:
            log.warning(f"Download failed ({e}); generating synthetic data")
            synthetic(7043).to_csv(p, index=False)
    return pd.read_csv(p)

def synthetic(n, seed=42):
    r = np.random.default_rng(seed)
    tenure = r.integers(0, 73, n)
    contract = r.choice(["Month-to-month","One year","Two year"], n, p=[.55,.21,.24])
    monthly = r.uniform(18, 119, n).round(2)
    logit = -1.2 - 0.04*tenure + 0.02*(monthly-65) + np.where(contract=="Month-to-month",1.4,-0.8)
    churn = r.random(n) < 1/(1+np.exp(-logit))
    return pd.DataFrame({"customerID":[f"C{i:05d}" for i in range(n)],
        "gender":r.choice(["Male","Female"],n),"SeniorCitizen":r.integers(0,2,n),
        "Partner":r.choice(["Yes","No"],n),"Dependents":r.choice(["Yes","No"],n),
        "tenure":tenure,"PhoneService":r.choice(["Yes","No"],n,p=[.9,.1]),
        "InternetService":r.choice(["DSL","Fiber optic","No"],n),
        "OnlineSecurity":r.choice(["Yes","No"],n),"TechSupport":r.choice(["Yes","No"],n),
        "Contract":contract,"PaperlessBilling":r.choice(["Yes","No"],n),
        "PaymentMethod":r.choice(["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"],n),
        "MonthlyCharges":monthly,"TotalCharges":(monthly*tenure).round(2),
        "Churn":np.where(churn,"Yes","No")})

def validate(df):
    report = {"rows": len(df), "duplicates": int(df.duplicated().sum()),
              "missing": df.isna().sum()[lambda s: s>0].to_dict()}
    assert "Churn" in df.columns, "target missing"
    log.info(f"Data quality report: {report}")
    return report

def clean(df):
    df = df.drop_duplicates().copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"]*df["tenure"])
    df["Churn"] = (df["Churn"].astype(str).str.strip()=="Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    return df.drop(columns=["customerID"], errors="ignore")
