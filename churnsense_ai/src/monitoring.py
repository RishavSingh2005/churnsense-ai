"""Stage 9 - MLOps monitoring: data drift with Population Stability Index (PSI)."""
import numpy as np, pandas as pd, json

def psi(expected, actual, bins=10):
    q = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    e = np.histogram(expected, q)[0] / len(expected) + 1e-6
    a = np.histogram(np.clip(actual, q[0], q[-1]), q)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))

def drift_report(train, current, cols=("tenure", "MonthlyCharges", "TotalCharges", "n_services", "charge_drift")):
    rep = {}
    for c in cols:
        v = psi(train[c].values, current[c].values)
        rep[c] = {"psi": round(v, 4), "status": "stable" if v < .1 else "moderate drift" if v < .25 else "SEVERE drift"}
    json.dump(rep, open("reports/drift_report.json", "w"), indent=2)
    return rep

def simulate_drift(df, seed=0):
    """Simulates next quarter's data (5% price rise, fewer new long-tenure customers) to demo monitoring."""
    r = np.random.default_rng(seed); d = df.sample(frac=.5, random_state=seed).copy()
    d["MonthlyCharges"] *= 1.05 + r.normal(0, .02, len(d)); d["tenure"] = (d["tenure"] * .85).round()
    return d
