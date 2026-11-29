from src.genai import retrieve, retention_email, _guard
from src.monitoring import psi
import numpy as np
class Offline:
    def chat(self, *a, **k): return None
def test_retrieval_finds_relevant_fact():
    kb = ["Churn rate for Contract = Month-to-month is 42.7%.", "Test ROC-AUC 0.85."]
    assert "Month-to-month" in retrieve("contract churn", kb, k=1)[0]
def test_email_fallback_and_guardrail():
    e = retention_email(Offline(), {"tenure": 3}, .8, "free tech support")
    assert "free tech support" in e and "Subject" in e
    assert "[redacted]" in _guard("mail me at a@b.com")
def test_psi_detects_drift():
    a = np.random.normal(0, 1, 5000)
    assert psi(a, a) < .05 and psi(a, a + 2) > .25
