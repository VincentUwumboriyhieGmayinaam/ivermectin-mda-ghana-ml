#!/usr/bin/env python3
"""ROC (Figure 4), SHAP importance + beeswarm (Figure 5), SHAP dependence (Figure 6), calibration (Figure S1),
knowledge-model SHAP (Figure S2). Also writes shap_importance.csv.
Usage: python3 05_figures_ml.py <ml_dir> <fig_dir>
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve, roc_auc_score

warnings.filterwarnings("ignore")
ML, FIG = Path(sys.argv[1]), Path(sys.argv[2])
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b3b3b3"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})

LABELS = {
    "age": "Age (years)", "education": "Educational level (0 none – 4 tertiary)", "n_children": "Number of children",
    "income": "Monthly income (GH₵)", "knowledge_pct": "Knowledge score (% correct)", "male": "Male sex",
    "married": "Married", "muslim_trad": "Muslim/traditional religion", "employed": "Employed",
    "src_relatives": "Information from relatives", "src_health_worker": "Information from health worker/volunteer",
    "src_info_centre": "Information from community information centre", "src_church_mosque": "Information from church/mosque",
    "no_cultural_barrier": "No cultural/religious barrier perceived", "willing_to_pay": "Willing to pay for ivermectin",
    "supports_longer_period": "Wants a longer distribution period",
    "nt_not_serious": "Non-takers see takers as 'not serious'", "nt_cowards": "Non-takers see takers as 'cowards'",
    "nt_ridiculous": "Non-takers see takers as 'ridiculous'", "t_ignorant": "Takers see non-takers as 'ignorant'",
    "t_go_blind": "Takers see non-takers as 'at risk of blindness'",
    "ethnicity": "Ethnicity", "subdistrict": "Sub-district",
}


def nice(f):
    for cat in ("ethnicity", "subdistrict"):
        if f.startswith(cat + "_"):
            return f"{LABELS[cat]}: {f[len(cat) + 1:]}"
    return LABELS.get(f, f)


metrics = pd.read_csv(ML / "cv_metrics.csv")
preds = pd.read_csv(ML / "cv_predictions.csv")
final = json.load(open(ML / "final_models.json"))
data = pd.read_csv(ML / "analytic_data.csv")
prim = metrics[metrics.analysis == "primary"]

# ----------------------------------------------------------------------------- Figure 4: ROC
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), dpi=300)
for ax, outcome, title in zip(axes, ["adherence", "knowledge"], ["A  Incomplete adherence", "B  Lower knowledge (aware participants)"]):
    m = prim[prim.outcome == outcome].sort_values("auc", ascending=False)
    best = m.iloc[0]["model"]
    highlight = [best] + [x for x in ["Logistic regression", "XGBoost"] if x != best][:1 if best != "Logistic regression" else 1]
    if best == "Logistic regression":
        highlight = [best, "XGBoost"]
    colors = dict(zip(highlight, [BLUE, ORANGE]))
    for _, r in m.iloc[::-1].iterrows():
        p = preds[(preds.analysis == "primary") & (preds.outcome == outcome) & (preds.model == r["model"])]
        fpr, tpr, _ = roc_curve(p.y, p.p)
        if r["model"] in colors:
            continue
        ax.plot(fpr, tpr, color=GREY, lw=1.0, alpha=0.9)
    for name in highlight:
        r = m[m.model == name].iloc[0]
        p = preds[(preds.analysis == "primary") & (preds.outcome == outcome) & (preds.model == name)]
        fpr, tpr, _ = roc_curve(p.y, p.p)
        ax.plot(fpr, tpr, color=colors[name], lw=2, label=f"{name}: AUC {r['auc']:.2f} ({r['auc_lo']:.2f}–{r['auc_hi']:.2f})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.plot([], [], color=GREY, lw=1, label="Other algorithms (see Table 4)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("1 – specificity"); ax.set_ylabel("Sensitivity")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=9, color=INK)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=6.8, handlelength=1.6)
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(FIG / "fig4_roc.png", bbox_inches="tight", facecolor="white")
plt.close(fig)


# ----------------------------------------------------------------------------- SHAP helpers
def shap_for(outcome, name, n_splits=5):
    """Out-of-fold SHAP: each participant is explained by a model (final hyper-parameters) not trained on them."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    pipe0 = joblib.load(ML / "models" / f"final__{outcome}__{name.replace(' ', '_')}.joblib")
    feats = final[outcome]["features"]
    ycol = "incomplete_adherence" if outcome == "adherence" else "low_knowledge"
    keep = data[ycol].notna()
    X, y = data.loc[keep, feats], data.loc[keep, ycol].values.astype(int)
    fn = list(pipe0[:-1].get_feature_names_out())
    SV = np.zeros((len(X), len(fn)))
    units = None
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=7)
    for tr, te in skf.split(X, y):
        pipe = clone(pipe0).fit(X.iloc[tr], y[tr])
        pre, clf = pipe[:-1], pipe[-1]
        Xtr, Xte = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])
        assert list(pre.get_feature_names_out()) == fn
        kind = type(clf).__name__
        if kind in ("XGBClassifier", "RandomForestClassifier", "DecisionTreeClassifier"):
            sv = np.asarray(shap.TreeExplainer(clf).shap_values(Xte))
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            units = "log-odds" if kind == "XGBClassifier" else "probability"
        elif kind == "LogisticRegression":
            sv = np.asarray(shap.LinearExplainer(clf, shap.maskers.Independent(Xtr, max_samples=1000)).shap_values(Xte))
            units = "log-odds"
        else:
            f = lambda z: clf.predict_proba(z)[:, 1]
            ex = shap.PermutationExplainer(f, shap.maskers.Independent(Xtr, max_samples=60), seed=1)
            sv = ex(Xte, max_evals=6 * Xte.shape[1] + 2, silent=True).values
            units = "probability"
        SV[te] = sv
    raw = pd.DataFrame(index=X.index)
    for f_ in fn:
        base = next((c for c in ("ethnicity", "subdistrict") if f_.startswith(c + "_")), None)
        if base:
            raw[f_] = (X[base] == f_[len(base) + 1:]).astype(float)
        else:
            raw[f_] = X[f_].fillna(X[f_].median())
    return pd.DataFrame(SV, columns=fn, index=X.index), raw, units


def aggregate(sv):
    agg = {}
    for c in sv.columns:
        base = next((b for b in ("ethnicity", "subdistrict") if c.startswith(b + "_")), c)
        agg.setdefault(base, 0)
        agg[base] = agg[base] + sv[c]
    return pd.DataFrame(agg)


def beeswarm(ax, sv, raw, top, units):
    order = sv.abs().mean().sort_values(ascending=False).index[:top][::-1]
    for i, f_ in enumerate(order):
        s = sv[f_].values
        v = raw[f_].values
        vv = pd.Series(v).rank(pct=True).values if np.unique(v).size > 2 else (v - v.min()) / (np.ptp(v) or 1)
        nb = 60
        bins = np.linspace(s.min() - 1e-9, s.max() + 1e-9, nb + 1)
        idx = np.digitize(s, bins)
        off = np.zeros_like(s)
        rng = np.random.default_rng(0)
        for b in np.unique(idx):
            mm = np.where(idx == b)[0]
            mm = mm[rng.permutation(len(mm))]
            k = np.arange(len(mm))
            off[mm] = ((k + 1) // 2) * np.where(k % 2 == 0, 1, -1) * 0.035
        off = np.clip(off, -0.42, 0.42)
        ax.scatter(s, i + off, c=SEQ(vv), s=6, linewidths=0, alpha=0.9, rasterized=True)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([nice(f) for f in order], fontsize=7)
    ax.set_xlabel(f"SHAP value ({units}; >0 = higher predicted risk)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    sm_ = plt.cm.ScalarMappable(cmap=SEQ); sm_.set_array([0, 1])
    cb = plt.colorbar(sm_, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["Low", "High"], fontsize=7)
    cb.set_label("Feature value", fontsize=7)
    cb.outline.set_visible(False)


imp_rows = []
best_adh = final["adherence"]["best_model"]
best_kn = final["knowledge"]["best_model"]
sv_a, raw_a, units_a = shap_for("adherence", best_adh)
agg_a = aggregate(sv_a)
for f_, v in agg_a.abs().mean().sort_values(ascending=False).items():
    imp_rows.append(dict(outcome="adherence", model=best_adh, feature=f_, label=LABELS.get(f_, f_), mean_abs_shap=v, units=units_a))
for f_, v in sv_a.abs().mean().sort_values(ascending=False).items():
    imp_rows.append(dict(outcome="adherence_dummies", model=best_adh, feature=f_, label=nice(f_), mean_abs_shap=v, units=units_a,
                         direction=float(np.corrcoef(raw_a[f_], sv_a[f_])[0, 1]) if raw_a[f_].std() > 0 else np.nan))

# consistency of predictor ranking across algorithms (adherence)
cons = {}
rank_tables = {best_adh: agg_a.abs().mean()}
for other in ["Logistic regression", "XGBoost"]:
    if other == best_adh:
        continue
    sv_o, raw_o, units_o = shap_for("adherence", other)
    agg_o = aggregate(sv_o)
    rank_tables[other] = agg_o.abs().mean()
    for f_, v in agg_o.abs().mean().sort_values(ascending=False).items():
        imp_rows.append(dict(outcome=f"adherence_{other}", model=other, feature=f_, label=LABELS.get(f_, f_), mean_abs_shap=v, units=units_o))
    for f_ in sv_o.columns:
        imp_rows.append(dict(outcome=f"adherence_{other}_dummies", model=other, feature=f_, label=nice(f_),
                             mean_abs_shap=sv_o[f_].abs().mean(), units=units_o,
                             direction=float(np.corrcoef(raw_o[f_], sv_o[f_])[0, 1]) if raw_o[f_].std() > 0 else np.nan))
from scipy.stats import spearmanr
base_rank = rank_tables[best_adh]
for other, rt in rank_tables.items():
    if other == best_adh:
        continue
    common = base_rank.index.intersection(rt.index)
    cons[other] = dict(spearman=float(spearmanr(base_rank[common], rt[common]).statistic),
                       top5=list(rt.sort_values(ascending=False).index[:5]))
cons[best_adh] = dict(top5=list(base_rank.sort_values(ascending=False).index[:5]))
json.dump(cons, open(ML / "shap_consistency.json", "w"), indent=2)
print("consistency:", json.dumps(cons, indent=1))

# ----------------------------------------------------------------------------- Figure 5: adherence SHAP
fig = plt.figure(figsize=(7.4, 5.2), dpi=300)
gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 1.25], wspace=0.95)
ax = fig.add_subplot(gs[0, 0])
imp = agg_a.abs().mean().sort_values(ascending=True).iloc[-15:]
ax.barh(range(len(imp)), imp.values, color=BLUE, height=0.62)
for i, v in enumerate(imp.values):
    ax.text(v + imp.max() * 0.02, i, f"{v:.3f}", va="center", fontsize=6.5, color=INK)
ax.set_yticks(range(len(imp)))
ax.set_yticklabels([LABELS.get(f, f) for f in imp.index], fontsize=7)
ax.set_xlabel(f"Mean |SHAP| ({units_a})")
ax.set_xlim(0, imp.max() * 1.25)
ax.set_title("A  Predictor importance", loc="left", fontweight="bold", fontsize=9, color=INK)
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax = fig.add_subplot(gs[0, 1])
beeswarm(ax, sv_a, raw_a, 15, units_a)
ax.set_title("B  Direction of effects (each dot = one participant)", loc="left", fontweight="bold", fontsize=9, color=INK)
fig.savefig(FIG / "fig5_shap_adherence.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ----------------------------------------------------------------------------- Figure 6: dependence
SHORT = {"knowledge_pct": "Knowledge score (% correct)", "education": "Education (0 none – 4 tertiary)",
         "age": "Age (years)", "income": "Monthly income (GH₵, log scale)", "n_children": "Number of children"}
cont = [f for f in ["knowledge_pct", "age", "income", "education", "n_children"] if f in sv_a.columns]
top_cont = sorted(cont, key=lambda f: -sv_a[f].abs().mean())[:4]
fig, axes = plt.subplots(1, len(top_cont), figsize=(7.6, 2.6), dpi=300, sharey=True)
for k, (ax, f_) in enumerate(zip(np.atleast_1d(axes), top_cont)):
    x = raw_a[f_].values.astype(float)
    xj = x + (np.random.default_rng(1).uniform(-0.15, 0.15, len(x)) if f_ in ("education", "n_children") else 0)
    ax.scatter(xj, sv_a[f_], s=5, color=BLUE, alpha=0.45, linewidths=0, rasterized=True)
    nq = min(8, np.unique(x).size)
    bins = pd.qcut(x, q=nq, duplicates="drop")
    q = pd.Series(sv_a[f_].values).groupby(bins, observed=True).mean()
    mids = pd.Series(x).groupby(bins, observed=True).median()
    ax.plot(mids.values, q.values, color=ORANGE, lw=2)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xlabel(SHORT[f_], fontsize=7)
    if f_ == "income":
        ax.set_xscale("log")
    ax.set_title("ABCD"[k], loc="left", fontweight="bold", fontsize=9, color=INK)
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
np.atleast_1d(axes)[0].set_ylabel(f"SHAP value ({units_a})")
fig.tight_layout(w_pad=1.2)
fig.savefig(FIG / "fig6_shap_dependence.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ----------------------------------------------------------------------------- Figure S1: calibration
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), dpi=300)
for ax, outcome, title, nb in zip(axes, ["adherence", "knowledge"], ["A  Incomplete adherence", "B  Lower knowledge (aware participants)"], [10, 10]):
    m = prim[prim.outcome == outcome].sort_values("auc", ascending=False)
    for name, col in [(m.iloc[0]["model"], BLUE), ("Logistic regression", ORANGE)] if m.iloc[0]["model"] != "Logistic regression" else [("Logistic regression", BLUE), ("XGBoost", ORANGE)]:
        p = preds[(preds.analysis == "primary") & (preds.outcome == outcome) & (preds.model == name)]
        b = pd.qcut(p.p, q=nb, duplicates="drop")
        g = p.groupby(b).agg(pm=("p", "mean"), ym=("y", "mean"))
        r = m[m.model == name].iloc[0]
        ax.plot(g.pm, g.ym, marker="o", ms=4, lw=1.6, color=col, label=f"{name} (slope {r['slope']:.2f}, intercept {r['citl']:.2f})")
    lim = max(0.05, float(preds[(preds.outcome == outcome)].p.max()) * 1.05)
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_xlim(0, min(1, lim)); ax.set_ylim(0, min(1, lim))
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed proportion")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=9, color=INK)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(fontsize=6.5, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "figS1_calibration.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ----------------------------------------------------------------------------- Figure S2: knowledge SHAP
sv_k, raw_k, units_k = shap_for("knowledge", best_kn)
agg_k = aggregate(sv_k)
for f_, v in agg_k.abs().mean().sort_values(ascending=False).items():
    imp_rows.append(dict(outcome="knowledge", model=best_kn, feature=f_, label=LABELS.get(f_, f_), mean_abs_shap=v, units=units_k))
for f_, v in sv_k.abs().mean().sort_values(ascending=False).items():
    imp_rows.append(dict(outcome="knowledge_dummies", model=best_kn, feature=f_, label=nice(f_), mean_abs_shap=v, units=units_k,
                         direction=float(np.corrcoef(raw_k[f_], sv_k[f_])[0, 1]) if raw_k[f_].std() > 0 else np.nan))
fig = plt.figure(figsize=(6.0, 3.6), dpi=300)
ax = fig.add_subplot(111)
beeswarm(ax, sv_k, raw_k, 12, units_k)
ax.set_title(f"Lower knowledge (aware participants) – {best_kn}", loc="left", fontweight="bold", fontsize=9, color=INK)
fig.savefig(FIG / "figS2_shap_knowledge.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
pd.DataFrame(imp_rows).to_csv(ML / "shap_importance.csv", index=False)
print("best adherence:", best_adh, "| best knowledge:", best_kn)
print(pd.DataFrame(imp_rows).query("outcome=='adherence'").head(12).to_string())
print(pd.DataFrame(imp_rows).query("outcome=='adherence_dummies'").head(15).to_string())
print(pd.DataFrame(imp_rows).query("outcome=='knowledge'").head(8).to_string())
