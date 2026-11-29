"""Stage 5 - The AI/ML stream: pipelines, model zoo, Optuna tuning, stacking, calibration."""
import json, joblib, numpy as np, pandas as pd, optuna
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from src.utils import log
optuna.logging.set_verbosity(optuna.logging.WARNING)

def preprocessor(X):
    num = X.select_dtypes("number").columns.tolist(); cat = X.select_dtypes("object").columns.tolist()
    return ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])

def model_zoo(spw):
    return {"LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "RandomForest": RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=42),
            "XGBoost": XGBClassifier(n_estimators=400, learning_rate=.05, max_depth=4, scale_pos_weight=spw, eval_metric="logloss", random_state=42),
            "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=.05, is_unbalance=True, verbose=-1, random_state=42),
            "NeuralNet": MLPClassifier((64,32), alpha=1e-3, early_stopping=True, max_iter=500, random_state=42)}

def tune_xgb(X, y, pre, spw, n_trials):
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    def objective(t):
        m = XGBClassifier(n_estimators=t.suggest_int("n_estimators",200,900),
            max_depth=t.suggest_int("max_depth",2,8), learning_rate=t.suggest_float("learning_rate",.01,.3,log=True),
            subsample=t.suggest_float("subsample",.6,1), colsample_bytree=t.suggest_float("colsample_bytree",.5,1),
            min_child_weight=t.suggest_int("min_child_weight",1,10), reg_lambda=t.suggest_float("reg_lambda",1e-3,10,log=True),
            scale_pos_weight=spw, eval_metric="logloss", random_state=42)
        return cross_val_score(Pipeline([("pre",pre),("m",m)]), X, y, cv=cv, scoring="roc_auc").mean()
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(objective, n_trials=n_trials)
    log.info(f"Optuna best AUC={st.best_value:.4f} params={st.best_params}")
    return st.best_params

def train_all(df, cfg):
    X, y = df.drop(columns=["Churn","segment"], errors="ignore"), df["Churn"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg["data"]["test_size"], stratify=y, random_state=42)
    spw = (ytr==0).sum()/(ytr==1).sum(); pre = preprocessor(Xtr)
    cv = StratifiedKFold(5, shuffle=True, random_state=42); board = {}
    zoo = model_zoo(spw)
    for name, m in zoo.items():
        s = cross_val_score(Pipeline([("pre",pre),("m",m)]), Xtr, ytr, cv=cv, scoring="roc_auc")
        board[name] = {"cv_auc_mean": s.mean(), "cv_auc_std": s.std()}; log.info(f"{name:20s} AUC {s.mean():.4f} +/- {s.std():.4f}")
    best = tune_xgb(Xtr, ytr, pre, spw, cfg["tuning"]["n_trials"])
    tuned = XGBClassifier(**best, scale_pos_weight=spw, eval_metric="logloss", random_state=42)
    stack = StackingClassifier([("xgb",tuned),("lgbm",zoo["LightGBM"]),("lr",zoo["LogisticRegression"])],
                               final_estimator=LogisticRegression(max_iter=1000), cv=5, n_jobs=-1)
    final = Pipeline([("pre",pre), ("m", CalibratedClassifierCV(stack, method="isotonic", cv=3))])
    final.fit(Xtr, ytr)
    joblib.dump(final, "models/churn_model.joblib")
    # separate interpretable tuned XGB for SHAP
    xgb_pipe = Pipeline([("pre",pre),("m",tuned)]).fit(Xtr, ytr); joblib.dump(xgb_pipe, "models/xgb_explainer.joblib")
    json.dump({"leaderboard":board,"xgb_best_params":best}, open("reports/leaderboard.json","w"), indent=2, default=float)
    return final, xgb_pipe, (Xtr, Xte, ytr, yte), board
