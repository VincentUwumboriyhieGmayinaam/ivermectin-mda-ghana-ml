#!/usr/bin/env python3
"""Clustering analyses: leave-one-sub-district-out (LOSO) validation and within-sub-district
(fixed-effects) logistic regression for incomplete adherence.
Usage: python3 06_cluster_analyses.py <ml_dir>
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ML = Path(sys.argv[1])
d = pd.read_csv(ML / "analytic_data.csv")
NUM = ["age", "education", "n_children", "income", "knowledge_pct"]
BIN = ["male", "married", "muslim_trad", "employed", "src_relatives", "src_health_worker", "src_info_centre",
       "src_church_mosque", "no_cultural_barrier", "willing_to_pay", "supports_longer_period", "nt_not_serious",
       "nt_cowards", "nt_ridiculous", "t_ignorant", "t_go_blind"]
CAT = ["ethnicity"]


def pre(num, bin_):
    return ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("bin", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("s", StandardScaler())]), bin_),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ("s", StandardScaler())]), CAT)])


MODELS = {
    "Logistic regression": (LogisticRegression(solver="saga", max_iter=20000),
                            {"clf__C": [0.01, 0.1, 1, 10], "clf__l1_ratio": [0.0, 0.5, 1.0]}),
    "Random forest": (RandomForestClassifier(n_estimators=300, random_state=2025, n_jobs=1),
                      {"clf__max_depth": [3, 5, None], "clf__min_samples_leaf": [3, 10, 20]}),
    "XGBoost": (XGBClassifier(n_estimators=200, learning_rate=0.05, random_state=2025, n_jobs=1, eval_metric="logloss", verbosity=0),
                {"clf__max_depth": [2, 3], "clf__min_child_weight": [1, 5], "clf__subsample": [0.7, 1.0]}),
}
out = {"loso": [], "fe": []}
for outcome, ycol, num, bin_ in [("adherence", "incomplete_adherence", NUM, BIN),
                                 ("knowledge", "low_knowledge", NUM[:4], BIN[:8])]:
    keep = d[ycol].notna().values
    X, y = d.loc[keep, num + bin_ + CAT].reset_index(drop=True), d.loc[keep, ycol].values.astype(int)
    g = d.loc[keep, "subdistrict"].values
    for name, (est, grid) in MODELS.items():
        P = np.zeros(len(y))
        per = []
        for tr, te in LeaveOneGroupOut().split(X, y, g):
            pipe = Pipeline([("pre", pre(num, bin_)), ("clf", clone(est))])
            s = GridSearchCV(pipe, grid, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=1), n_jobs=2)
            s.fit(X.iloc[tr], y[tr])
            p = s.predict_proba(X.iloc[te])[:, 1]
            P[te] = p
            per.append(dict(subdistrict=g[te][0], n=int(len(te)), events=int(y[te].sum()),
                            auc=float(roc_auc_score(y[te], p)) if 0 < y[te].sum() < len(te) else None,
                            mean_pred=float(p.mean()), observed=float(y[te].mean())))
        out["loso"].append(dict(outcome=outcome, model=name, pooled_auc=float(roc_auc_score(y, P)), per=per))
        print(outcome, name, round(roc_auc_score(y, P), 3), [(r["subdistrict"], r["auc"] and round(r["auc"], 2)) for r in per])

# within-sub-district (fixed-effects) logistic regression for incomplete adherence
f = d.copy()
f["inadequate_k"] = f["inadequate_knowledge"]
f["edu_secondary_plus"] = (f["education"] >= 3).astype(float)
f["age10"] = f["age"] / 10
f["no_health_worker"] = 1 - f["src_health_worker"]
f["not_willing_to_pay"] = 1 - f["willing_to_pay"]
preds = [("inadequate_k", "Inadequate knowledge"), ("edu_secondary_plus", "Senior high or tertiary education"),
         ("no_health_worker", "No information from health worker/volunteer"),
         ("not_willing_to_pay", "Not willing to pay for ivermectin"), ("age10", "Age (per 10 years)"), ("male", "Male sex")]
cols = [c for c, _ in preds]
f = f.dropna(subset=cols + ["incomplete_adherence"])
Xfe = pd.get_dummies(f["subdistrict"], drop_first=True, dtype=float)
Xfe = sm.add_constant(pd.concat([f[cols], Xfe], axis=1))
m = sm.Logit(f["incomplete_adherence"], Xfe).fit(disp=0)
ci = m.conf_int()
for c, lab in preds:
    out["fe"].append(dict(var=c, label=lab, OR=float(np.exp(m.params[c])), lo=float(np.exp(ci.loc[c, 0])),
                          hi=float(np.exp(ci.loc[c, 1])), p=float(m.pvalues[c])))
    print(lab, round(np.exp(m.params[c]), 2), round(np.exp(ci.loc[c, 0]), 2), round(np.exp(ci.loc[c, 1]), 2), round(m.pvalues[c], 4))
out["fe_n"] = int(len(f))
out["fe_ref"] = sorted(f["subdistrict"].unique())[0]
json.dump(out, open(ML / "cluster_analyses.json", "w"), indent=2)
