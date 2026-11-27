"""Extended hyper-parameter tuning (sensitivity analysis).

Same repeated nested cross-validation as script 02 (outer 5-fold x 5 repeats, same
random partitions; inner stratified 5-fold, AUC), but each inner search uses Bayesian
optimisation (Optuna TPE sampler, 40 trials) over wide, mostly continuous search spaces
instead of a small grid. Output: results/ml/tuning_extended.csv and a cache.
Usage: python 08_extended_tuning.py <results/ml dir>
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import optuna
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED, N_TRIALS = 2025, 40
OUT = Path(sys.argv[1])
d = pd.read_csv(OUT / "analytic_data.csv")
NUM1 = ["age", "education", "n_children", "income"]
BIN1 = ["male", "married", "muslim_trad", "employed"]
EXTRA_BIN = ["src_relatives", "src_health_worker", "src_info_centre", "src_church_mosque",
             "no_cultural_barrier", "willing_to_pay", "supports_longer_period",
             "nt_not_serious", "nt_cowards", "nt_ridiculous", "t_ignorant", "t_go_blind"]
SOURCES = ["src_relatives", "src_health_worker", "src_info_centre", "src_church_mosque"]
SPECS = {"knowledge": dict(y="low_knowledge", num=NUM1, bin=BIN1 + SOURCES, cat=["ethnicity", "subdistrict"]),
         "adherence": dict(y="incomplete_adherence", num=NUM1 + ["knowledge_pct"], bin=BIN1 + EXTRA_BIN,
                           cat=["ethnicity", "subdistrict"])}


def make_pre(s):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), s["num"]),
        ("bin", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("sc", StandardScaler())]), s["bin"]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                          ("sc", StandardScaler())]), s["cat"])])


def suggest(name, t):
    if name == "Logistic regression":
        return LogisticRegression(solver="saga", max_iter=20000, random_state=SEED,
                                  C=t.suggest_float("C", 1e-4, 1e2, log=True),
                                  l1_ratio=t.suggest_float("l1_ratio", 0, 1))
    if name == "Decision tree":
        return DecisionTreeClassifier(random_state=SEED, max_depth=t.suggest_int("max_depth", 1, 10),
                                      min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 60),
                                      ccp_alpha=t.suggest_float("ccp_alpha", 1e-5, 0.05, log=True),
                                      criterion=t.suggest_categorical("criterion", ["gini", "entropy"]))
    if name == "Random forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=1,
                                      n_estimators=t.suggest_int("n_estimators", 100, 500, step=100),
                                      max_depth=t.suggest_int("max_depth", 2, 16),
                                      min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 40),
                                      max_features=t.suggest_float("max_features", 0.1, 1.0),
                                      class_weight=None)
    if name == "XGBoost":
        return XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss", tree_method="hist", verbosity=0,
                             n_estimators=t.suggest_int("n_estimators", 50, 600, step=50),
                             max_depth=t.suggest_int("max_depth", 1, 6),
                             learning_rate=t.suggest_float("learning_rate", 0.005, 0.3, log=True),
                             subsample=t.suggest_float("subsample", 0.5, 1.0),
                             colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                             min_child_weight=t.suggest_float("min_child_weight", 0.5, 20, log=True),
                             gamma=t.suggest_float("gamma", 1e-4, 5, log=True),
                             reg_alpha=t.suggest_float("reg_alpha", 1e-4, 10, log=True),
                             reg_lambda=t.suggest_float("reg_lambda", 1e-2, 50, log=True))
    if name == "Support vector machine":
        return SVC(kernel="rbf", probability=True, random_state=SEED,
                   C=t.suggest_float("C", 1e-3, 1e3, log=True),
                   gamma=t.suggest_float("gamma", 1e-4, 1, log=True))
    if name == "k-nearest neighbours":
        return KNeighborsClassifier(n_neighbors=t.suggest_int("n_neighbors", 5, 121, step=2),
                                    weights=t.suggest_categorical("weights", ["uniform", "distance"]),
                                    p=t.suggest_categorical("p", [1, 2]))
    if name == "Naive Bayes":
        return GaussianNB(var_smoothing=t.suggest_float("var_smoothing", 1e-12, 1.0, log=True))


MODELS = ["Logistic regression", "Decision tree", "Random forest", "XGBoost",
          "Support vector machine", "k-nearest neighbours", "Naive Bayes"]


def run_fold(X, y, tr, te, name, s, seed):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    Xtr, ytr = X.iloc[tr], y[tr]

    def objective(t):
        clf = suggest(name, t)
        if isinstance(clf, SVC):          # AUC needs only the decision function during tuning
            clf.set_params(probability=False)
        pipe = Pipeline([("pre", make_pre(s)), ("clf", clf)])
        return cross_val_score(pipe, Xtr, ytr, cv=inner, scoring="roc_auc", n_jobs=1).mean()

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(objective, n_trials=N_TRIALS)
    pipe = Pipeline([("pre", make_pre(s)), ("clf", suggest(name, optuna.trial.FixedTrial(st.best_params)))])
    pipe.fit(Xtr, ytr)
    return te, pipe.predict_proba(X.iloc[te])[:, 1], st.best_value, st.best_params


cache_path = OUT / "tuning_extended_cache.joblib"
cache = joblib.load(cache_path) if cache_path.exists() else {}
order = sys.argv[2:] or [f"{o}|{m}" for o in ["adherence", "knowledge"] for m in MODELS]
for key in order:
    if key in cache:
        continue
    outcome, name = key.split("|")
    s = SPECS[outcome]
    keep = d[s["y"]].notna().values
    X = d.loc[keep, s["num"] + s["bin"] + s["cat"]].reset_index(drop=True)
    y = d.loc[keep, s["y"]].values.astype(int)
    rkf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)   # same partitions as script 02
    t0 = time.time()
    res = Parallel(n_jobs=2)(delayed(run_fold)(X, y, tr, te, name, s, SEED + i)
                             for i, (tr, te) in enumerate(rkf.split(X, y)))
    P = np.full((5, len(y)), np.nan)
    fold_auc, inner_auc, params = [], [], []
    for i, (te, p, iv, bp) in enumerate(res):
        P[i // 5, te] = p
        fold_auc.append(roc_auc_score(y[te], p)); inner_auc.append(iv); params.append(bp)
    cache[key] = dict(P=P, y=y, fold_auc=fold_auc, inner_auc=inner_auc, params=params)
    joblib.dump(cache, cache_path)
    print(f"{key:40s} foldAUC={np.mean(fold_auc):.3f} inner={np.mean(inner_auc):.3f} {time.time()-t0:.0f}s", flush=True)

# summary
rng = np.random.default_rng(SEED)
rows = []
for key, c in cache.items():
    y, p = c["y"], np.nanmean(c["P"], axis=0)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    bs = [roc_auc_score(y[np.r_[a, b]], p[np.r_[a, b]]) for a, b in
          ((rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(2000))]
    o, m = key.split("|")
    rows.append(dict(outcome=o, model=m, auc=roc_auc_score(y, p), lo=np.percentile(bs, 2.5),
                     hi=np.percentile(bs, 97.5), fold_auc_mean=np.mean(c["fold_auc"]),
                     fold_auc_sd=np.std(c["fold_auc"], ddof=1), inner_auc_mean=np.mean(c["inner_auc"])))
pd.DataFrame(rows).to_csv(OUT / "tuning_extended.csv", index=False)
