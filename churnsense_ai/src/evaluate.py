"""Stage 6 - Evaluation, profit-optimal threshold, explainability (SHAP)."""
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt, shap
from sklearn.metrics import (roc_auc_score, average_precision_score, classification_report,
    roc_curve, precision_recall_curve, confusion_matrix, brier_score_loss, ConfusionMatrixDisplay)
from sklearn.calibration import calibration_curve
FIG = "reports/figures"

def profit_curve(y, p, b):
    th = np.linspace(.05,.95,91); out = []
    for t in th:
        tgt = p>=t; tp = ((tgt)&(y==1)).sum()
        profit = tp*b["offer_success_rate"]*b["customer_ltv"] - tgt.sum()*b["retention_cost"]
        out.append(profit)
    return th, np.array(out)

def evaluate(model, xgb_pipe, split, cfg):
    Xtr, Xte, ytr, yte = split; p = model.predict_proba(Xte)[:,1]; y = yte.values
    th, prof = profit_curve(y, p, cfg["business"]); t_best = th[prof.argmax()]
    m = {"roc_auc":roc_auc_score(y,p), "pr_auc":average_precision_score(y,p), "brier":brier_score_loss(y,p),
         "best_threshold":float(t_best), "max_profit":float(prof.max()),
         "profit_target_everyone":float(prof[0]), "report":classification_report(y,p>=t_best,output_dict=True)}
    # lift at top decile
    order = np.argsort(-p); top = y[order][:len(y)//10]; m["top_decile_lift"] = top.mean()/y.mean()
    fig, ax = plt.subplots(2,2, figsize=(13,10))
    f,t,_ = roc_curve(y,p); ax[0,0].plot(f,t,label=f"AUC={m['roc_auc']:.3f}"); ax[0,0].plot([0,1],[0,1],"--"); ax[0,0].set_title("ROC"); ax[0,0].legend()
    pr,rc,_ = precision_recall_curve(y,p); ax[0,1].plot(rc,pr); ax[0,1].set_title(f"Precision-Recall (AP={m['pr_auc']:.3f})")
    fp,mp = calibration_curve(y,p,n_bins=10); ax[1,0].plot(mp,fp,"o-"); ax[1,0].plot([0,1],[0,1],"--"); ax[1,0].set_title("Calibration")
    ax[1,1].plot(th,prof); ax[1,1].axvline(t_best,ls="--",c="r"); ax[1,1].set_title(f"Profit curve (best t={t_best:.2f}, ${prof.max():,.0f})")
    plt.tight_layout(); plt.savefig(f"{FIG}/07_model_eval.png", dpi=120); plt.close()
    ConfusionMatrixDisplay(confusion_matrix(y,p>=t_best)).plot(); plt.savefig(f"{FIG}/08_confusion.png", dpi=120); plt.close()
    # SHAP explainability
    pre, xgb = xgb_pipe.named_steps["pre"], xgb_pipe.named_steps["m"]
    Xs = pd.DataFrame(pre.transform(Xte), columns=pre.get_feature_names_out())
    sv = shap.TreeExplainer(xgb).shap_values(Xs)
    shap.summary_plot(sv, Xs, show=False, max_display=15); plt.tight_layout(); plt.savefig(f"{FIG}/09_shap_summary.png", dpi=120); plt.close()
    imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
    imp.head(20).to_csv("reports/shap_importance.csv"); m["top_drivers"] = imp.head(8).round(4).to_dict()
    # fairness check across gender / senior
    fair = {}
    for g in ["gender","SeniorCitizen"]:
        if g in Xte: fair[g] = {str(k): float(roc_auc_score(y[Xte[g].values==k], p[Xte[g].values==k]))
                                for k in Xte[g].unique() if len(set(y[Xte[g].values==k])) == 2}
    m["fairness_auc_by_group"] = fair
    json.dump(m, open("reports/metrics.json","w"), indent=2, default=float)
    return m
