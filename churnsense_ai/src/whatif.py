"""Stage 10 - Counterfactual "what-if" engine + customer lifetime value (CLV)."""
import pandas as pd, numpy as np
from src.features import engineer, DERIVED

LEVERS = {"Contract": ["One year", "Two year"], "TechSupport": ["Yes"], "OnlineSecurity": ["Yes"],
          "PaymentMethod": ["Credit card (automatic)"]}

def base(row):
    return row.drop(columns=[c for c in DERIVED if c in row.columns])

def what_if(model, row, discount_options=(0.0, 0.1, 0.2)):
    """Try each business lever on one customer and report the new churn probability."""
    raw = base(row.copy()); p0 = model.predict_proba(engineer(raw))[0, 1]; out = []
    for col, vals in LEVERS.items():
        for v in vals:
            if col in raw and raw[col].iloc[0] != v:
                r = raw.copy(); r[col] = v; p = model.predict_proba(engineer(r))[0, 1]
                out.append({"change": f"{col} -> {v}", "new_prob": p, "reduction": p0 - p})
    for d in discount_options[1:]:
        r = raw.copy(); r["MonthlyCharges"] *= (1 - d); p = model.predict_proba(engineer(r))[0, 1]
        out.append({"change": f"{int(d*100)}% discount", "new_prob": p, "reduction": p0 - p})
    return p0, pd.DataFrame(out).sort_values("reduction", ascending=False)

def clv(monthly, churn_prob, margin=0.6, discount=0.01, horizon=36):
    """Expected CLV = sum of margin * monthly revenue * survival^t, discounted."""
    monthly_churn = 1 - (1 - np.clip(churn_prob, 1e-3, .999)) ** (1 / 12)
    t = np.arange(1, horizon + 1)[:, None]
    return (margin * monthly * ((1 - monthly_churn) ** t) / ((1 + discount) ** t)).sum(0)
