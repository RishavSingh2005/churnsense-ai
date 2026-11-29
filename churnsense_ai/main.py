"""ChurnSense AI - end-to-end pipeline. Run: python main.py  [--fast] [--no-genai]"""
import sys, pandas as pd
from src.utils import load_config, ensure_dirs, log
from src.data import load_raw, validate, clean
from src.features import engineer
from src.eda import run_eda
from src.segmentation import segment
from src.train import train_all
from src.evaluate import evaluate
from src.recommend import action_plan
from src.monitoring import drift_report, simulate_drift
from src.genai import run_genai

def main(argv=None):
    argv = sys.argv if argv is None else argv
    cfg = load_config(); ensure_dirs()
    if "--fast" in argv:   # quick build for cloud hosting
        cfg["tuning"]["n_trials"] = 5; cfg["genai"]["n_emails"] = 5
    df = clean(load_raw(cfg)); validate(df)
    df = engineer(df); df.to_csv("data/processed/features.csv", index=False)
    eda = run_eda(df)
    df, profiles, _ = segment(df, cfg["segmentation"]["k_range"]); log.info(f"\n{profiles}")
    model, xgb_pipe, split, board = train_all(df, cfg)
    m = evaluate(model, xgb_pipe, split, cfg)
    plan = action_plan(model, split[1], m["best_threshold"], cfg["business"]["customer_ltv"])
    drift = drift_report(split[0], simulate_drift(split[1])); log.info(f"Drift: {drift}")
    if "--no-genai" not in argv:
        run_genai(cfg, model, xgb_pipe, plan, m, profiles, eda["stats"], df, cfg["genai"]["n_emails"])
        log.info("GenAI outputs: reports/genai_outreach.csv, executive_report.md, segment_strategy.md")
    log.info(f"TEST ROC-AUC {m['roc_auc']:.4f} | PR-AUC {m['pr_auc']:.4f} | lift@10% {m['top_decile_lift']:.2f}x")
    log.info(f"Profit-optimal threshold {m['best_threshold']:.2f} -> projected profit ${m['max_profit']:,.0f}")
    log.info(f"High-risk customers flagged: {(plan.risk_tier=='High').sum()}")

if __name__ == "__main__":
    main()
