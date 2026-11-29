"""Stage 4 - Unsupervised customer segmentation (KMeans + PCA)."""
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

COLS = ["tenure","MonthlyCharges","TotalCharges","n_services","charge_drift"]

def segment(df, k_range=(2,8)):
    X = StandardScaler().fit_transform(df[COLS])
    scores = {k: silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit_predict(X))
              for k in range(k_range[0], k_range[1]+1)}
    best = max(scores, key=scores.get)
    df = df.copy(); df["segment"] = KMeans(best, n_init=10, random_state=42).fit_predict(X)
    prof = df.groupby("segment")[COLS+["Churn"]].mean().round(2)
    prof["size"] = df["segment"].value_counts().sort_index()
    prof["persona"] = prof.apply(_persona, axis=1)
    p2 = PCA(2).fit_transform(X)
    plt.figure(figsize=(8,6)); plt.scatter(p2[:,0], p2[:,1], c=df["segment"], s=6, cmap="tab10")
    plt.title(f"Customer segments (k={best}, PCA view)"); plt.tight_layout()
    plt.savefig("reports/figures/06_segments.png", dpi=120); plt.close()
    prof.to_csv("reports/segments.csv")
    return df, prof, scores

def _persona(r):
    if r.tenure < 15 and r.Churn > .35: return "At-risk newcomers"
    if r.tenure > 45 and r.MonthlyCharges > 70: return "Loyal premium"
    if r.MonthlyCharges < 40: return "Budget basics"
    return "Steady mid-tier"
