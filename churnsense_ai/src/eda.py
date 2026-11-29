"""Stage 3 - Exploratory & statistical analysis (the Data Science stream)."""
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from src.utils import log
sns.set_theme(style="whitegrid", palette="viridis")
FIG = "reports/figures"

def run_eda(df):
    out = {}
    out["churn_rate"] = df["Churn"].mean()
    # 1. Target distribution
    ax = df["Churn"].value_counts().plot.bar(color=["#2a9d8f","#e76f51"]); ax.set_title("Churn distribution")
    plt.tight_layout(); plt.savefig(f"{FIG}/01_target.png", dpi=120); plt.close()
    # 2. Numeric distributions by churn
    fig, axes = plt.subplots(1,3, figsize=(16,4))
    for a,c in zip(axes,["tenure","MonthlyCharges","TotalCharges"]):
        sns.kdeplot(data=df, x=c, hue="Churn", fill=True, ax=a, common_norm=False)
    plt.tight_layout(); plt.savefig(f"{FIG}/02_numeric_kde.png", dpi=120); plt.close()
    # 3. Churn rate by categorical
    cats = [c for c in df.select_dtypes("object").columns]
    rates = {c: df.groupby(c)["Churn"].mean() for c in cats}
    fig, axes = plt.subplots((len(cats)+2)//3, 3, figsize=(18, 4*((len(cats)+2)//3)))
    for a,c in zip(axes.flat, cats):
        rates[c].sort_values().plot.barh(ax=a, color="#264653"); a.set_title(f"Churn rate by {c}")
    plt.tight_layout(); plt.savefig(f"{FIG}/03_cat_churn_rates.png", dpi=110); plt.close()
    # 4. Correlation heatmap
    num = df.select_dtypes("number")
    plt.figure(figsize=(10,8)); sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
    plt.title("Correlation matrix"); plt.tight_layout(); plt.savefig(f"{FIG}/04_corr.png", dpi=120); plt.close()
    # 5. Cohort survival curve (Kaplan-Meier style, no extra libs)
    km = survival_curve(df)
    plt.figure(figsize=(9,5))
    for k,v in km.items(): plt.step(v.index, v.values, where="post", label=k)
    plt.title("Customer survival by contract (Kaplan-Meier)"); plt.xlabel("tenure (months)"); plt.ylabel("P(still a customer)")
    plt.legend(); plt.tight_layout(); plt.savefig(f"{FIG}/05_survival.png", dpi=120); plt.close()
    out["stats"] = hypothesis_tests(df, cats)
    log.info(f"EDA done. Churn rate = {out['churn_rate']:.2%}")
    return out

def survival_curve(df, group="Contract"):
    curves = {}
    for g, d in df.groupby(group):
        s, surv = 1.0, {}
        for t in sorted(d["tenure"].unique()):
            at_risk = (d["tenure"]>=t).sum(); events = ((d["tenure"]==t)&(d["Churn"]==1)).sum()
            if at_risk: s *= 1-events/at_risk
            surv[t] = s
        curves[g] = pd.Series(surv)
    return curves

def hypothesis_tests(df, cats):
    rows = []
    for c in cats:   # Chi-square + Cramer's V effect size
        ct = pd.crosstab(df[c], df["Churn"]); chi2, p, *_ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2/(ct.values.sum()*(min(ct.shape)-1)))
        rows.append({"feature":c,"test":"chi2","p_value":p,"effect":v})
    for c in df.select_dtypes("number").columns.drop("Churn"):   # Mann-Whitney U
        a, b = df.loc[df.Churn==1,c], df.loc[df.Churn==0,c]
        u, p = stats.mannwhitneyu(a, b)
        rows.append({"feature":c,"test":"mann_whitney","p_value":p,"effect":abs(1-2*u/(len(a)*len(b)))})
    res = pd.DataFrame(rows).sort_values("effect", ascending=False)
    res["significant"] = res["p_value"] < 0.05/len(res)   # Bonferroni corrected
    res.to_csv("reports/statistical_tests.csv", index=False)
    return res
