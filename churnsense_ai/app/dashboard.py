"""Streamlit dashboard. Run: streamlit run app/dashboard.py"""
import json, os, sys, joblib, pandas as pd, plotly.express as px, streamlit as st
sys.path.append(os.getcwd())
from src.features import engineer
from src.utils import load_config
from src.llm import LLM
from src.genai import ask_data, retention_email
from src.whatif import what_if
st.set_page_config("ChurnSense AI", "🧠", layout="wide")
st.title("🧠 ChurnSense AI - Customer Churn Intelligence")
# Streamlit Cloud secrets -> environment variables (API keys, provider override)
try:
    for k, v in st.secrets.items():
        if isinstance(v, str): os.environ.setdefault(k, v)
except Exception:
    pass
cfg = load_config()
if os.environ.get("LLM_PROVIDER"): cfg["genai"]["provider"] = os.environ["LLM_PROVIDER"]
if os.environ.get("LLM_MODEL"): cfg["genai"]["model"] = os.environ["LLM_MODEL"]
llm = LLM(cfg)
NEEDED = ["data/processed/features.csv", "reports/metrics.json", "models/churn_model.joblib", "reports/retention_action_plan.csv"]
missing = [f for f in NEEDED if not os.path.exists(f)]
if missing:   # first launch on a fresh server: build everything once
    with st.spinner("First launch: training models and building reports (about 2-5 minutes)..."):
        try:
            import main as pipeline
            pipeline.main(["main.py", "--fast"])
        except Exception as e:
            st.error(f"Pipeline failed: {e}. Run `python main.py` locally and check the logs."); st.stop()
    st.cache_data.clear(); st.rerun()

@st.cache_resource
def load_model(): return joblib.load("models/churn_model.joblib")
@st.cache_data
def load_data(): return pd.read_csv("data/processed/features.csv"), json.load(open("reports/metrics.json"))
model = load_model(); df, m = load_data()
kb = json.load(open("reports/knowledge_base.json")) if os.path.exists("reports/knowledge_base.json") else []
t = st.tabs(["📊 Insights","🤖 Model","🎯 Action plan","🔮 What-if simulator","💬 AI Copilot","✉️ GenAI outreach","📡 Monitoring"])
with t[0]:
    c = st.columns(4); c[0].metric("Customers", f"{len(df):,}"); c[1].metric("Churn rate", f"{df.Churn.mean():.1%}")
    c[2].metric("Avg monthly $", f"{df.MonthlyCharges.mean():.0f}"); c[3].metric("Revenue at risk/mo", f"${df[df.Churn==1].MonthlyCharges.sum():,.0f}")
    col = st.selectbox("Churn rate by", df.select_dtypes("object").columns)
    st.plotly_chart(px.bar(df.groupby(col).Churn.mean().reset_index(), x=col, y="Churn", color="Churn", color_continuous_scale="Reds"), use_container_width=True)
with t[1]:
    c = st.columns(4); c[0].metric("ROC-AUC", f"{m['roc_auc']:.3f}"); c[1].metric("PR-AUC", f"{m['pr_auc']:.3f}")
    c[2].metric("Top-10% lift", f"{m['top_decile_lift']:.2f}x"); c[3].metric("Projected profit", f"${m['max_profit']:,.0f}")
    for f in ["07_model_eval","09_shap_summary","05_survival","06_segments"]:
        if os.path.exists(f"reports/figures/{f}.png"): st.image(f"reports/figures/{f}.png")
with t[2]:
    plan = pd.read_csv("reports/retention_action_plan.csv")
    tiers = st.multiselect("Risk tier", ["High","Medium","Low"], default=["High"])
    view = plan[plan.risk_tier.isin(tiers)]
    c = st.columns(3); c[0].metric("Customers shown", f"{len(view):,}")
    c[1].metric("Expected loss", f"${view.expected_loss.sum():,.0f}"); c[2].metric("Avg churn risk", f"{view.churn_prob.mean():.1%}" if len(view) else "-")
    st.dataframe(view[["churn_prob","risk_tier","clv","expected_loss","recommended_action","Contract","tenure"]].head(200), use_container_width=True)
    st.download_button("⬇️ Download action plan", view.to_csv(index=False), "retention_action_plan.csv")
with t[3]:
    i = st.number_input("Customer row", 0, len(df)-1, 0)
    row = df.drop(columns=["Churn"]).iloc[[i]]
    p0, opts = what_if(model, row)
    st.metric("Current churn probability", f"{p0:.1%}")
    show = opts.assign(new_prob=opts.new_prob.map("{:.1%}".format), reduction=opts.reduction.map("{:+.1%}".format))
    st.write("Best levers to keep this customer:"); st.dataframe(show, use_container_width=True, hide_index=True)
    if len(opts) and st.button("✨ Draft retention email with the best lever"):
        st.text(retention_email(llm, row.iloc[0], p0, opts.iloc[0]["change"]))
with t[4]:
    st.caption(f"LLM provider: {cfg['genai']['provider']} - answers are grounded in the pipeline's computed facts")
    q = st.chat_input("Ask e.g. 'Which segment should we target first and why?'")
    if q:
        st.session_state.setdefault("chat", []).append(("user", q))
        ans, ctx = ask_data(llm, q, kb); st.session_state.chat.append(("assistant", ans)); st.session_state.ctx = ctx
    for role, msg in st.session_state.get("chat", []): st.chat_message(role).write(msg)
    if st.session_state.get("ctx"):
        with st.expander("Facts used"): st.write(st.session_state.ctx)
    if False:
        ans, ctx = "", []
with t[5]:
    if os.path.exists("reports/genai_outreach.csv"):
        o = pd.read_csv("reports/genai_outreach.csv")
        for _, r in o.head(10).iterrows():
            with st.expander(f"Customer at {r.churn_prob:.0%} risk"): st.markdown(r.explanation); st.text(r.email)
    for f in ["executive_report.md","segment_strategy.md"]:
        if os.path.exists(f"reports/{f}"): st.markdown(open(f"reports/{f}").read())
with t[6]:
    if os.path.exists("reports/drift_report.json"):
        d = pd.DataFrame(json.load(open("reports/drift_report.json"))).T; st.dataframe(d)
        st.plotly_chart(px.bar(d.reset_index(), x="index", y="psi", color="status", title="Population Stability Index"), use_container_width=True)
        st.caption("PSI < 0.1 stable · 0.1-0.25 moderate drift · > 0.25 severe drift, retrain")
    else:
        st.info("No drift report yet - run `python main.py`.")
