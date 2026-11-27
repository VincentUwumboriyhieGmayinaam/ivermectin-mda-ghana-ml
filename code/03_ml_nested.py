#!/usr/bin/env python3
"""
Machine-learning analysis with repeated nested cross-validation.

Usage: python3 03_ml_nested.py <data.dta> <measurement_dir> <output_dir> [analysis ...]
  analyses: primary  sens_nosub   (default: both)

Outcomes are coded 1 = adverse outcome (target for programme action):
  primary       incomplete adherence (behavioural definition); lower knowledge (below-median knowledge score
                among participants who had heard of onchocerciasis)
  sens_nosub    primary outcomes, sub-district removed from the feature set

Design: outer 5-fold CV x 5 repeats (performance), inner 5-fold CV (hyper-parameter tuning, AUC).
Each participant's out-of-fold probabilities are averaged over the 5 repeats; metrics are computed
on these cross-validated predictions (AUC with stratified bootstrap 95% CI).
"""
import sys, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import joblib
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 2025
N_BOOT = 2000
OUTER_SPLITS, OUTER_REPEATS, INNER_SPLITS = 5, 5, 5

DATA, MEAS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ANALYSES = sys.argv[4:] or ["primary", "sens_nosub"]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "models").mkdir(exist_ok=True)


# ----------------------------------------------------------------------------- data
def load():
    with pd.io.stata.StataReader(DATA) as r:
        raw = r.read(convert_categoricals=False)
    raw = raw.copy()
    m = pd.read_csv(MEAS / "outcomes.csv")
    d = pd.DataFrame(index=raw.index)
    d["inadequate_knowledge"] = 1 - m["know_new"]
    # ML knowledge target: below-median  knowledge among participants who had heard of onchocerciasis
    # (the <80% classification mostly identifies the 32 who had never heard of it, leaving no variation to model)
    aware = raw["X1"] != 0
    med = m.loc[aware, "know_pct"].median()
    d["low_knowledge"] = np.where(aware, (m["know_pct"] < med).astype(float), np.nan)
    d["incomplete_adherence"] = 1 - m["adh_new"]
    d["age"] = raw["Whatisyourage"].astype(float)
    d["male"] = (raw["S_Whatisyoursex"] == 2).astype(float)
    d["ethnicity"] = raw["S_Whatisyourethnicity"].map({1: "Akan", 4: "Northerner", 2: "Other", 3: "Other", 5: "Other"})
    d["education"] = raw["Educational_level"].astype(float) - 1
    d["married"] = raw["Marital_status"].map({1: 0.0, 2: 1.0})
    has_child = raw["S_Doyouhavechildren"] == 2
    d["n_children"] = np.where(has_child, raw["Ifyeshowmanyarethey"], 0.0)
    d["muslim_trad"] = (raw["Religion"] != 1).astype(float)
    d["employed"] = raw["Occupation_status"].map({1: 0.0, 2: 1.0, 3: 0.0})
    d["income"] = raw["Whatisyouraveragemonthlyinc"].astype(float)
    d["subdistrict"] = raw["Nameofsubdistrict"].astype(str).str.strip()
    d["knowledge_pct"] = m["know_pct"]
    for new, old in [("src_relatives", "AA"), ("src_health_worker", "AB"),
                     ("src_info_centre", "AC"), ("src_church_mosque", "AD")]:
        d[new] = raw[old].fillna(0.0)
    cr = raw["Arethereanyculturalorreligi1"]
    d["no_cultural_barrier"] = np.where(cr.isna(), np.nan, (cr == 2).astype(float))
    wp = raw["Areyoureadytopayinthefutu1"]
    d["willing_to_pay"] = np.where(wp.isna(), np.nan, (wp == 3).astype(float))
    ext = raw["Shouldtheperiodinweeksford"].astype(str).str.strip()
    d["supports_longer_period"] = np.where(ext == "", np.nan, (ext == "yes it should").astype(float))
    for new, old in [("nt_not_serious", "EO"), ("nt_cowards", "EP"), ("nt_ridiculous", "EQ"),
                     ("t_ignorant", "EV"), ("t_go_blind", "EX")]:
        d[new] = raw[old].astype(float)
    return d


d = load()
d.to_csv(OUT / "analytic_data.csv", index=False)

NUM1 = ["age", "education", "n_children", "income"]
BIN1 = ["male", "married", "muslim_trad", "employed"]
SOURCES = ["src_relatives", "src_health_worker", "src_info_centre", "src_church_mosque"]
EXTRA_BIN = ["src_relatives", "src_health_worker", "src_info_centre", "src_church_mosque",
             "no_cultural_barrier", "willing_to_pay", "supports_longer_period",
             "nt_not_serious", "nt_cowards", "nt_ridiculous", "t_ignorant", "t_go_blind"]


def spec(outcome_col, adherence_model, with_sub=True):
    cat = ["ethnicity"] + (["subdistrict"] if with_sub else [])
    if adherence_model:
        return dict(y=outcome_col, num=NUM1 + ["knowledge_pct"], bin=BIN1 + EXTRA_BIN, cat=cat)
    if outcome_col == "low_knowledge":   # information sources are valid predictors once unaware participants are excluded
        return dict(y=outcome_col, num=NUM1, bin=BIN1 + SOURCES, cat=cat)
    return dict(y=outcome_col, num=NUM1, bin=BIN1, cat=cat)


ANALYSIS_SPECS = {
    "primary": {"knowledge": spec("low_knowledge", False), "adherence": spec("incomplete_adherence", True)},
    "sens_nosub": {"knowledge": spec("low_knowledge", False, False),
                   "adherence": spec("incomplete_adherence", True, False)},
}
SENS_MODELS = ["Logistic regression", "Random forest", "XGBoost"]


def make_pre(s):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), s["num"]),
        ("bin", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("sc", StandardScaler())]), s["bin"]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                          ("sc", StandardScaler())]), s["cat"]),
    ], verbose_feature_names_out=False)


def model_space():
    return {
        "Logistic regression": (LogisticRegression(solver="saga", max_iter=20000, random_state=SEED),
                                {"clf__C": [0.01, 0.1, 1, 10], "clf__l1_ratio": [0.0, 0.5, 1.0]}, None),
        "Decision tree": (DecisionTreeClassifier(random_state=SEED),
                          {"clf__max_depth": [2, 3, 4, 5], "clf__min_samples_leaf": [5, 10, 20]}, None),
        "Random forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
                          {"clf__max_depth": [3, 5, None], "clf__min_samples_leaf": [3, 10, 20],
                           "clf__max_features": ["sqrt", 0.5]}, 10),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss", tree_method="hist", verbosity=0),
                    {"clf__n_estimators": [100, 300], "clf__max_depth": [2, 3, 4], "clf__learning_rate": [0.03, 0.1],
                     "clf__subsample": [0.7, 1.0], "clf__colsample_bytree": [0.7, 1.0],
                     "clf__min_child_weight": [1, 5], "clf__reg_lambda": [1, 10]}, 10),
        "Support vector machine": (SVC(kernel="rbf", probability=True, random_state=SEED),
                                   {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]}, None),
        "k-nearest neighbours": (KNeighborsClassifier(),
                                 {"clf__n_neighbors": [15, 31, 51], "clf__weights": ["uniform", "distance"]}, None),
        "Naive Bayes": (GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}, None),
    }


def searcher(pipe, grid, n_iter, seed):
    inner = StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=seed)
    if n_iter is None:
        return GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
    return RandomizedSearchCV(pipe, grid, n_iter=n_iter, scoring="roc_auc", cv=inner, n_jobs=1,
                              refit=True, random_state=seed)


def run_fold(X, y, tr, te, est, grid, n_iter, s, seed):
    pipe = Pipeline([("pre", make_pre(s)), ("clf", clone(est))])
    srch = searcher(pipe, grid, n_iter, seed)
    srch.fit(X.iloc[tr], y[tr])
    p = srch.best_estimator_.predict_proba(X.iloc[te])[:, 1]
    return te, p, float(y[tr].mean()), {k.replace("clf__", ""): v for k, v in srch.best_params_.items()}


def point_metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec_ = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    f1 = 2 * ppv * sens / (ppv + sens) if (ppv and sens and (ppv + sens)) else np.nan
    return dict(auc=roc_auc_score(y, p), accuracy=(tp + tn) / len(y), sensitivity=sens, specificity=spec_,
                ppv=ppv, npv=npv, f1=f1, brier=brier_score_loss(y, p), tp=tp, fp=fp, tn=tn, fn=fn)


def strat_boot(y, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]


def calib(y, p):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(pc / (1 - pc))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(citl), float(slope)


cache_path = OUT / "cv_cache.joblib"
cache = joblib.load(cache_path) if cache_path.exists() else {}

for analysis in ANALYSES:
    for outcome, s in ANALYSIS_SPECS[analysis].items():
        feats = s["num"] + s["bin"] + s["cat"]
        mask = d[s["y"]].notna().values
        idx = np.where(mask)[0]
        X = d.loc[mask, feats].reset_index(drop=True)
        y = d.loc[mask, s["y"]].values.astype(int)
        names = list(model_space().keys()) if analysis == "primary" else SENS_MODELS
        for name in names:
            key = f"{analysis}|{outcome}|{name}"
            if key in cache:
                continue
            est, grid, n_iter = model_space()[name]
            t0 = time.time()
            n_rep = OUTER_REPEATS if analysis == "primary" else 2
            rkf = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS, n_repeats=n_rep, random_state=SEED)
            jobs = list(rkf.split(X, y))
            res = Parallel(n_jobs=2)(delayed(run_fold)(X, y, tr, te, est, grid, n_iter, s, SEED + i)
                                     for i, (tr, te) in enumerate(jobs))
            P = np.full((n_rep, len(y)), np.nan)
            fold_auc, fold_thr, params = [], [], []
            for i, (te, p, prev, bp) in enumerate(res):
                P[i // OUTER_SPLITS, te] = p
                fold_auc.append(roc_auc_score(y[te], p))
                fold_thr.append(prev)
                params.append(bp)
            cache[key] = dict(P=P, fold_auc=fold_auc, fold_thr=fold_thr, params=params, y=y, idx=idx)
            joblib.dump(cache, cache_path)
            print(f"{key:55s} foldAUC={np.mean(fold_auc):.3f}±{np.std(fold_auc, ddof=1):.3f} "
                  f"[{time.time() - t0:.0f}s]", flush=True)

# ----------------------------------------------------------------------------- summarise
rows, diffs, preds = [], [], []
for key, c in cache.items():
    analysis, outcome, name = key.split("|")
    y = c["y"]
    p = c["P"].mean(0)  # repeat-averaged cross-validated prediction
    thr = float(np.mean(c["fold_thr"]))  # classification threshold = outcome prevalence in training folds
    pm = point_metrics(y, p, thr)
    rng = np.random.default_rng(SEED)
    boots = [strat_boot(y, rng) for _ in range(N_BOOT)]
    bm = pd.DataFrame([point_metrics(y[ib], p[ib], thr) for ib in boots])
    citl, slope = calib(y, p)
    rep_auc = [roc_auc_score(y, c["P"][r]) for r in range(c["P"].shape[0])]
    row = dict(analysis=analysis, outcome=outcome, model=name, n=len(y), events=int(y.sum()), n_repeats=int(c["P"].shape[0]),
               fold_auc_mean=float(np.mean(c["fold_auc"])), fold_auc_sd=float(np.std(c["fold_auc"], ddof=1)),
               repeat_auc_min=float(min(rep_auc)), repeat_auc_max=float(max(rep_auc)),
               threshold=thr, citl=citl, slope=slope)
    for k in ["auc", "accuracy", "sensitivity", "specificity", "ppv", "npv", "f1", "brier"]:
        row[k] = float(pm[k])
        row[k + "_lo"] = float(bm[k].quantile(0.025))
        row[k + "_hi"] = float(bm[k].quantile(0.975))
    for k in ["tp", "fp", "tn", "fn"]:
        row[k] = int(pm[k])
    row["brier_null"] = float(y.mean() * (1 - y.mean()))
    row["scaled_brier"] = 1 - row["brier"] / row["brier_null"]
    rows.append(row)
    lr_key = f"{analysis}|{outcome}|Logistic regression"
    if name != "Logistic regression" and lr_key in cache:
        plr = cache[lr_key]["P"].mean(0)
        dd = np.array([roc_auc_score(y[ib], p[ib]) - roc_auc_score(y[ib], plr[ib]) for ib in boots])
        diffs.append(dict(analysis=analysis, outcome=outcome, model=name,
                          diff=float(roc_auc_score(y, p) - roc_auc_score(y, plr)),
                          lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5)),
                          p=float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))))
    idx = c.get("idx", np.arange(len(y)))
    for i, yy, pp in zip(idx, y, p):
        preds.append(dict(analysis=analysis, outcome=outcome, model=name, row=int(i), y=int(yy), p=float(pp)))

res = pd.DataFrame(rows).sort_values(["analysis", "outcome", "auc"], ascending=[True, True, False])
res.to_csv(OUT / "cv_metrics.csv", index=False)
pd.DataFrame(diffs).to_csv(OUT / "auc_vs_lr.csv", index=False)
pd.DataFrame(preds).to_csv(OUT / "cv_predictions.csv", index=False)
print(res[["analysis", "outcome", "model", "events", "auc", "auc_lo", "auc_hi", "fold_auc_mean", "fold_auc_sd",
           "sensitivity", "specificity", "brier", "scaled_brier", "slope", "citl"]].round(3).to_string())

# ----------------------------------------------------------------------------- final models (primary) for interpretation
best = {}
for outcome, s in ANALYSIS_SPECS["primary"].items():
    sub = res[(res.analysis == "primary") & (res.outcome == outcome)].sort_values("auc", ascending=False)
    if sub.empty:
        continue
    feats = s["num"] + s["bin"] + s["cat"]
    mask = d[s["y"]].notna().values
    X, y = d.loc[mask, feats], d.loc[mask, s["y"]].values.astype(int)
    fitted = {}
    for name in list(dict.fromkeys([sub.iloc[0]["model"], "XGBoost", "Logistic regression"])):
        est, grid, n_iter = model_space()[name]
        pipe = Pipeline([("pre", make_pre(s)), ("clf", clone(est))])
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
        if n_iter is None:
            srch = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=2, refit=True)
        else:
            srch = RandomizedSearchCV(pipe, grid, n_iter=n_iter, scoring="roc_auc", cv=cv, n_jobs=2, refit=True,
                                      random_state=SEED)
        srch.fit(X, y)
        joblib.dump(srch.best_estimator_, OUT / "models" / f"final__{outcome}__{name.replace(' ', '_')}.joblib")
        fitted[name] = {k.replace("clf__", ""): (v if not isinstance(v, np.generic) else v.item())
                        for k, v in srch.best_params_.items()}
    best[outcome] = dict(best_model=sub.iloc[0]["model"], final_params=fitted, features=feats)
json.dump(best, open(OUT / "final_models.json", "w"), indent=2, default=str)
json.dump({k: dict(spec=v) for k, v in ANALYSIS_SPECS.items()}, open(OUT / "specs.json", "w"), indent=2)
print(json.dumps(best, indent=1, default=str))
