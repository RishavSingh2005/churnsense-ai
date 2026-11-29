# 🧠 ChurnSense AI: Customer Churn Intelligence Platform

> An end-to-end **Data Science + AI/ML** system that predicts which customers will leave, **explains why**, groups them into personas, and recommends **the retention action that makes the most money**.

## 🏗️ Architecture
```
Raw data ─► Validation & cleaning ─► Feature engineering ─┬─► EDA + statistics + survival analysis   (DATA SCIENCE)
                                                          ├─► KMeans segmentation + personas           (UNSUPERVISED ML)
                                                          └─► Model zoo ─► Optuna ─► Stacking ─► Calibration (SUPERVISED ML)
                                                                     │
                       SHAP explainability ◄─ Evaluation ─► Profit-optimal threshold ─► Retention action plan
                                                                     │
                                          FastAPI (real-time)  +  Streamlit dashboard  +  Docker
```

## ✨ What makes it stand out
| Stream | Techniques |
|---|---|
| **Data Science** | Data quality report, KDE & cohort plots, correlation analysis, **Kaplan-Meier survival curves**, **chi-square / Mann-Whitney tests with Cramér's V effect sizes and Bonferroni correction** |
| **Feature Eng.** | Price drift, services count, value-per-service, tenure buckets, risk flags |
| **Unsupervised ML** | KMeans picked by silhouette score, PCA visualization, auto-generated personas |
| **Supervised ML** | LogReg, Random Forest, XGBoost, LightGBM, neural net (MLP), 5-fold stratified CV leaderboard |
| **Advanced AI** | **Optuna Bayesian tuning**, **stacking ensemble**, **isotonic probability calibration**, class-imbalance handling |
| **Explainable AI** | SHAP global importance and summary plots, **fairness AUC across gender / senior groups** |
| **Business AI** | **Profit curve → threshold that maximizes money, not accuracy**, top-decile lift, per-customer action plan |
| **MLOps** | Config-driven, modular `src/`, unit tests, REST API, dashboard, Docker |

## 🤖 GenAI layer (v2)
LLM features **grounded in the pipeline's own numbers**, so the LLM writes the text but doesn't make up facts:
| Feature | What it does |
|---|---|
| **Customer explainer** | Turns each customer's SHAP values into a 3-bullet plain-English reason for call-centre agents |
| **Retention email writer** | Writes a personalized email per high-risk customer, using only the approved offer |
| **Insight Copilot (RAG)** | Chat with your data: TF-IDF retrieval over computed facts, then an LLM answer with sources shown |
| **Executive report** | Auto-written markdown board report (`reports/executive_report.md`) |
| **Strategy agent** | Campaign plan per customer segment (`reports/segment_strategy.md`) |
| **Guardrails** | Facts-only system prompt, PII redaction, offline fallback when no API key is set |

Providers: `offline` (default, no key needed), `openai`, `groq` (free tier), `gemini`, `ollama` (fully local). Set `genai.provider` in `config.yaml` and export `OPENAI_API_KEY` / `GROQ_API_KEY` / `GEMINI_API_KEY`.

## 🆕 More features (v2)
- **What-if simulator**: tries each business lever (contract, tech support, auto-pay, discounts) on a customer and ranks them by how much they cut churn risk
- **Customer lifetime value**: a survival-based CLV estimate; expected loss = churn probability × CLV
- **Drift monitoring**: Population Stability Index per feature, with a simulated "next quarter" dataset to demo alerts
- **API v2**: `/predict`, `/whatif`, `/retention-email`, `/ask`
- **Dashboard v2**: 7 tabs (Insights, Model, Action plan, What-if, AI Copilot, GenAI outreach, Monitoring)

## 🚀 Quick start
```bash
pip install -r requirements.txt
python main.py                      # full pipeline (downloads data automatically)
streamlit run app/dashboard.py      # interactive dashboard
uvicorn app.api:app --reload        # API → http://127.0.0.1:8000/docs
pytest -q                           # tests
```

## ☁️ Deploy
Free hosting on Streamlit Community Cloud. See [DEPLOY.md](DEPLOY.md).

## 📁 Structure
```
churnsense_ai/
├── config.yaml            # all settings and business assumptions
├── main.py                # orchestrates the pipeline
├── src/  data · features · eda · segmentation · train · evaluate · recommend
├── app/  dashboard.py (Streamlit) · api.py (FastAPI)
├── notebooks/ChurnSense_Walkthrough.ipynb
├── tests/ · Dockerfile · requirements.txt
└── reports/  figures, metrics.json, leaderboard.json, statistical_tests.csv, retention_action_plan.csv
```

## 📈 Typical results (IBM Telco dataset)
ROC-AUC ≈ 0.84–0.86 · top-10% lift ≈ 2.5–3× · the profit-optimal threshold usually lands at 0.25–0.35, well below the default 0.5. That gap is the key business insight.

## 💡 Key insights you will discover
- Month-to-month contracts churn about 3× more than two-year contracts
- The first 6 months are the danger zone (survival curve drops steeply)
- Fiber customers without tech support are the highest-risk group
- Electronic-check payers churn much more than auto-pay customers

## 🔮 Extensions
MLflow tracking · drift monitoring (Evidently) · uplift modeling · CI/CD deployment
