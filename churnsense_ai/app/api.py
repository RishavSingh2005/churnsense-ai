"""REST API. Run: uvicorn app.api:app --reload  -> docs at /docs"""
import joblib, json, os, sys, pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
sys.path.append(os.getcwd())
from src.features import engineer
from src.utils import load_config
from src.llm import LLM
from src.genai import ask_data, retention_email
from src.whatif import what_if, clv
app = FastAPI(title="ChurnSense AI API", version="2.0")
cfg = load_config(); llm = LLM(cfg)
model = joblib.load("models/churn_model.joblib"); TH = json.load(open("reports/metrics.json"))["best_threshold"]
KB = json.load(open("reports/knowledge_base.json")) if os.path.exists("reports/knowledge_base.json") else []
class Customer(BaseModel):
    gender: str = "Female"; SeniorCitizen: int = 0; Partner: str = "No"; Dependents: str = "No"
    tenure: int = 3; PhoneService: str = "Yes"; MultipleLines: str = "No"; InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"; OnlineBackup: str = "No"; DeviceProtection: str = "No"; TechSupport: str = "No"
    StreamingTV: str = "Yes"; StreamingMovies: str = "Yes"; Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"; PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 95.0; TotalCharges: float = 285.0
class Question(BaseModel):
    question: str
def _df(c): return pd.DataFrame([c.model_dump()])
@app.get("/health")
def health(): return {"status": "ok", "llm_provider": cfg["genai"]["provider"]}
@app.post("/predict")
def predict(c: Customer):
    p = float(model.predict_proba(engineer(_df(c)))[0, 1])
    return {"churn_probability": round(p, 4), "high_risk": p >= TH, "threshold": TH,
            "clv": round(float(clv(c.MonthlyCharges, p)), 2)}
@app.post("/whatif")
def whatif(c: Customer):
    p0, opts = what_if(model, engineer(_df(c)))
    return {"current": round(float(p0), 4), "levers": opts.round(4).to_dict("records")}
@app.post("/retention-email")
def email(c: Customer):
    p0, opts = what_if(model, engineer(_df(c)))
    return {"churn_probability": round(float(p0), 4), "email": retention_email(llm, c.model_dump(), p0, opts.iloc[0]["change"])}
@app.post("/ask")
def ask(q: Question):
    ans, ctx = ask_data(llm, q.question, KB); return {"answer": ans, "sources": ctx}
