"""Stage 7 - Prescriptive AI: turn predictions into per-customer retention actions."""
import pandas as pd, numpy as np
from src.whatif import clv
RULES = [("Contract","Month-to-month","Offer 15% discount to move to annual contract"),
         ("TechSupport","No","Give 3 months free Tech Support"),
         ("OnlineSecurity","No","Bundle free Online Security add-on"),
         ("PaymentMethod","Electronic check","Incentivise switch to auto-pay ($5 credit)")]

def action_plan(model, X, threshold, ltv=None):
    p = model.predict_proba(X)[:,1]
    df = X.copy(); df["churn_prob"] = p.round(3); df["clv"] = clv(df["MonthlyCharges"].values, p).round(0)
    df["expected_loss"] = (p*df["clv"]).round(0)
    low = min(0.3, threshold / 2)   # keeps bins strictly increasing for any threshold
    df["risk_tier"] = pd.cut(p, [-0.001, low, threshold, 1.001], labels=["Low", "Medium", "High"])
    def act(r):
        a = [msg for col,val,msg in RULES if col in r and r[col]==val]
        if r.get("is_new",0): a.append("Assign onboarding success manager")
        return "; ".join(a[:2]) or "Loyalty thank-you note"
    df["recommended_action"] = df.apply(act, axis=1)
    df = df.sort_values("expected_loss", ascending=False)
    df.to_csv("reports/retention_action_plan.csv", index=False)
    return df
