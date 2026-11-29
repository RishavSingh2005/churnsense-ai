"""Stage 8 - GenAI layer. Grounded LLM features on top of the ML outputs:
  1. explain_customer      -> plain-English reason a customer is at risk (from local SHAP values)
  2. retention_email       -> personalized retention email per high-risk customer
  3. executive_report      -> board-ready markdown summary of the whole analysis
  4. ask_data (Insight Copilot) -> answer business questions, grounded in computed facts (RAG over reports)
  5. strategy_agent        -> segment-level retention campaign plan
Every prompt is grounded in numbers the pipeline computed, so the LLM writes but does not invent facts.
Every function has an offline template fallback, so the project runs without an API key."""
import json, re, numpy as np, pandas as pd
from src.llm import LLM

SYS = ("You are ChurnSense AI, a senior customer-retention analyst at a telecom company. "
       "Use ONLY the facts provided. Never invent numbers. Be concise and specific.")
PII = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\b\d{10}\b")

def _guard(text):              # simple output guardrail: strip any PII-like strings
    return PII.sub("[redacted]", text or "")

def readable(feat):
    return feat.replace("cat__", "").replace("num__", "").replace("_", " ")

def explain_customer(llm, row, shap_row, prob):
    top = sorted(shap_row.items(), key=lambda kv: -abs(kv[1]))[:5]
    facts = "\n".join(f"- {readable(k)}: {'raises' if v>0 else 'lowers'} risk (impact {v:+.3f})" for k, v in top)
    out = llm.chat(SYS, f"Customer churn probability: {prob:.0%}.\nTop drivers from SHAP:\n{facts}\n"
                        "Explain in 3 short bullet points why this customer may leave, for a call-centre agent.")
    return _guard(out) or f"Churn risk {prob:.0%}. Main drivers:\n{facts}"

def retention_email(llm, row, prob, action, tone="warm"):
    facts = (f"tenure={row.get('tenure')} months, contract={row.get('Contract')}, "
             f"monthly bill=${row.get('MonthlyCharges')}, internet={row.get('InternetService')}, "
             f"churn risk={prob:.0%}, approved offer: {action}")
    out = llm.chat(SYS, f"Write a {tone}, short (under 120 words) retention email to a customer. "
                        f"Facts: {facts}. Offer ONLY the approved offer. Do not mention churn or risk scores. "
                        "Include a subject line.")
    return _guard(out) or (f"Subject: A little thank-you from us\n\nHi there,\n\nYou have been with us for "
            f"{row.get('tenure')} months and we would love to keep making your service better. As a thank-you, "
            f"we would like to offer you: {action}.\n\nJust reply to this email to claim it.\n\nWarm regards,\nCustomer Care Team")

def build_knowledge(metrics, profiles, stats_df, df):
    """Turn pipeline outputs into a list of short grounded fact strings (the RAG corpus)."""
    k = [f"Overall churn rate is {df.Churn.mean():.1%} across {len(df):,} customers.",
         f"Test ROC-AUC {metrics['roc_auc']:.3f}, PR-AUC {metrics['pr_auc']:.3f}, top-10% lift {metrics['top_decile_lift']:.2f}x.",
         f"Profit-optimal threshold is {metrics['best_threshold']:.2f} with projected profit ${metrics['max_profit']:,.0f}."]
    for c in [c for c in df.select_dtypes("object").columns]:
        for lvl, r in df.groupby(c)["Churn"].mean().items():
            k.append(f"Churn rate for {c} = {lvl} is {r:.1%}.")
    for f, v in metrics.get("top_drivers", {}).items(): k.append(f"SHAP driver {readable(f)} has mean impact {v:.3f}.")
    for seg, r in profiles.iterrows():
        k.append(f"Segment {seg} '{r.persona}': {int(r['size'])} customers, avg tenure {r.tenure}, "
                 f"avg monthly ${r.MonthlyCharges}, churn {r.Churn:.0%}.")
    for _, r in stats_df.head(10).iterrows():
        k.append(f"Statistical test on {r.feature}: effect size {r.effect:.3f}, significant={r.significant}.")
    return k

def retrieve(question, knowledge, k=8):
    """Lightweight TF-IDF retrieval (no vector DB needed)."""
    if not knowledge: return []
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    v = TfidfVectorizer(stop_words="english").fit(knowledge + [question])
    sims = cosine_similarity(v.transform([question]), v.transform(knowledge))[0]
    return [knowledge[i] for i in np.argsort(-sims)[:k]]

def ask_data(llm, question, knowledge):
    ctx = retrieve(question, knowledge)
    if not ctx: return "No knowledge base yet - run `python main.py` (without --no-genai) first.", []
    out = llm.chat(SYS, "Facts:\n" + "\n".join(f"- {c}" for c in ctx) +
                   f"\n\nQuestion: {question}\nAnswer using only these facts. If they are not enough, say so.")
    return _guard(out) or "Most relevant facts:\n" + "\n".join(f"- {c}" for c in ctx[:5]), ctx

def executive_report(llm, knowledge):
    out = llm.chat(SYS, "Facts:\n" + "\n".join(knowledge[:60]) +
                   "\n\nWrite a markdown executive report with sections: Summary, Key Churn Drivers, "
                   "Customer Segments, Model Performance, Financial Impact, Recommended Actions.", max_tokens=1200)
    return out or "# ChurnSense AI - Executive Report\n\n" + "\n".join(f"- {k}" for k in knowledge[:25])

def strategy_agent(llm, profiles):
    table = profiles.to_string()
    out = llm.chat(SYS, f"Customer segments:\n{table}\n\nFor each segment, propose one retention campaign "
                        "(channel, offer, timing, KPI). Return a markdown table.", max_tokens=900)
    return out or "| Segment | Campaign |\n|---|---|\n" + "\n".join(
        f"| {r.persona} | {'Onboarding call + contract upgrade offer' if r.Churn>.3 else 'Loyalty reward'} |"
        for _, r in profiles.iterrows())

def run_genai(cfg, model, xgb_pipe, plan, metrics, profiles, stats_df, df, n_emails=20):
    llm = LLM(cfg)
    pre, xgb = xgb_pipe.named_steps["pre"], xgb_pipe.named_steps["m"]
    import shap
    top = plan[plan.risk_tier == "High"].head(n_emails)
    feats = top.drop(columns=["churn_prob","expected_loss","risk_tier","recommended_action","clv"], errors="ignore")
    Xs = pd.DataFrame(pre.transform(feats), columns=pre.get_feature_names_out())
    sv = shap.TreeExplainer(xgb).shap_values(Xs)
    rows = []
    for i, (_, r) in enumerate(top.iterrows()):
        shap_row = dict(zip(Xs.columns, sv[i]))
        rows.append({"churn_prob": r.churn_prob, "explanation": explain_customer(llm, r, shap_row, r.churn_prob),
                     "email": retention_email(llm, r, r.churn_prob, r.recommended_action)})
    pd.DataFrame(rows).to_csv("reports/genai_outreach.csv", index=False)
    knowledge = build_knowledge(metrics, profiles, stats_df, df)
    json.dump(knowledge, open("reports/knowledge_base.json", "w"), indent=1)
    open("reports/executive_report.md", "w").write(executive_report(llm, knowledge))
    open("reports/segment_strategy.md", "w").write(strategy_agent(llm, profiles))
    return knowledge
