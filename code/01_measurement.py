#!/usr/bin/env python3
"""
Scoring and psychometric evaluation of the knowledge scale; behavioural adherence outcome.

Usage: python3 01_measurement.py <data.dta> <output_dir>

Steps
  1. Score every knowledge item as correct (1) / not correct (0) from the raw responses
     (skipped questions = 0; distractor options = 1 only when the question was answered and the
     wrong option was NOT selected).
  2. Item analysis: proportion correct, corrected item-rest correlation, KR-20, McDonald's omega
     (one-factor model on tetrachoric correlations), eigenvalues, parallel analysis, 2PL IRT.
  3. Response frequencies for the 11 adherence items.
  4. Outcomes: adequate knowledge (>=80% of items correct); complete adherence (dosed twice and took all
     doses offered in the previous year, and dosed in the current year's round).
  5. Known-groups validity and sub-district (interviewer-cluster) intraclass correlation.
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.stats import multivariate_normal
import factor_analyzer.factor_analyzer as _fa_mod
from sklearn.utils import check_array as _sk_check_array
from factor_analyzer import FactorAnalyzer
from girth import twopl_mml, ability_eap


def _check_array(*args, **kw):  # factor_analyzer uses an argument name removed in scikit-learn 1.8+
    if "force_all_finite" in kw:
        kw["ensure_all_finite"] = kw.pop("force_all_finite")
    return _sk_check_array(*args, **kw)


_fa_mod.check_array = _check_array

warnings.filterwarnings("ignore")
SEED = 2025
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

with pd.io.stata.StataReader(DATA) as r:
    raw = r.read(convert_categoricals=False)
raw = raw.copy()
s = lambda c: raw[c].astype(str).str.strip()

# ----------------------------------------------------------------------------- knowledge items
K = pd.DataFrame(index=raw.index)
K["Heard of onchocerciasis"] = (s("Haveyoueverheardaboutonchoc") == "Yes").astype(int)
K["Onchocerciasis is a disease"] = (s("Ifyeswhatisit") == "Disease").astype(int)
K["Knows how it is transmitted"] = (s("Doyouknowhowonchocerciasisi") == "Yes").astype(int)
K["Transmitted by an insect"] = (s("Ifyeshowisonchocerciasistr") == "By an insect").astype(int)
K["Vector is the blackfly"] = (s("Ifitisaninsectwhatisthe") == "Blackfly").astype(int)
K["Transmitted through bites"] = s("Howdoesitinsecttransmits").str.startswith("Through continuous bites").astype(int)
K["Knows a drug exists"] = (s("Doyouknowthatthereisadrug") == "Yes").astype(int)
K["Drug is ivermectin"] = (s("Ifyeswhatisthenameofthe") == "Ivermectine").astype(int)
K["Clinical state can preclude treatment"] = (s("Cansomeonesclinicalstatepre") == "Yes").astype(int)
K["Children can take ivermectin"] = (s("Canchildrentakeivermectinedr") == "Yes").astype(int)
K["Everyone is at equal risk"] = (s("Areyouawarethateveryoneint") == "Yes").astype(int)

def opt(col, correct):
    answered = raw[col].notna()
    sel = raw[col].fillna(0) == 1
    return ((sel if correct else (~sel)) & answered).astype(int)

multi = [  # (column, label, option is correct?)
    ("AN", "Symptom: skin rash", True), ("AO", "Symptom: fever (distractor)", False),
    ("AP", "Symptom: diarrhoea (distractor)", False), ("AQ", "Symptom: itching", True),
    ("AR", "Symptom: eye redness", True),
    ("AT", "Effect: blindness/visual impairment", True), ("AU", "Effect: extreme itching", True),
    ("AV", "Effect: skin disfigurement", True), ("AW", "Effect: enlarged (hanging) groin", True),
    ("AX", "Effect: light sensitivity", True),
    ("AZ", "Prevention: medication", True), ("BA", "Prevention: long-sleeved clothing", True),
    ("BB", "Prevention: bed nets (distractor)", False), ("BC", "Prevention: nutritious meals (distractor)", False),
    ("BD", "Prevention: killing the vector", True),
    ("BI", "Ivermectin prevents itching", True), ("BJ", "Ivermectin prevents malaria (distractor)", False),
    ("BK", "Ivermectin prevents rashes", True),
    ("BT", "Exclusion: seriously ill", True), ("BU", "Exclusion: pregnant/breastfeeding", True),
    ("BV", "Exclusion: height <90 cm", True), ("BW", "Exclusion: blind people (distractor)", False),
]
for col, label, ok in multi:
    K[label] = opt(col, ok)

never_heard = raw["X1"] == 0

# ----------------------------------------------------------------------------- adherence items
A_items = {
    "A_Ever_takenIver": ("Ever taken ivermectin", "Own dosing"),
    "A_Times_ivertaken": ("Takes ivermectin twice a year", "Own dosing"),
    "A_Dosed_withverdrug": ("Dosed this year", "Own dosing"),
    "A_times": ("Doses received this year (1–2)", "Own dosing"),
    "A_times_doselastyear": ("Dosed twice last year", "Own dosing"),
    "A_took_alldoselyear": ("Took all doses last year", "Own dosing"),
    "A_Long_inweeksdistri": ("Knows distribution lasts two weeks", "Programme knowledge"),
    "A_times_iverdistributed": ("Knows ivermectin is distributed twice yearly", "Programme knowledge"),
    "A_Realtive_takenIver": ("A relative has taken ivermectin", "Relatives' uptake"),
    "A_allrelative": ("All relatives took ivermectin last year", "Relatives' uptake"),
    "A_RelativestakeiverMDA": ("Relatives took ivermectin this year", "Relatives' uptake"),
}
A = pd.DataFrame({lab: raw[c] for c, (lab, _) in A_items.items()})
A_bin = A.copy()
A_bin["Doses received this year (1–2)"] = (A["Doses received this year (1–2)"] == 2).astype(float).where(A["Doses received this year (1–2)"].notna())
A_bin0 = A_bin.fillna(0).astype(int)  # unanswered = not affirmative
domains = {lab: dom for c, (lab, dom) in A_items.items()}


# ----------------------------------------------------------------------------- psychometric helpers
def kr20(X):
    X = np.asarray(X, float)
    k = X.shape[1]
    p = X.mean(0)
    return k / (k - 1) * (1 - (p * (1 - p)).sum() / X.sum(1).var(ddof=1))


def alpha(X):
    X = np.asarray(X, float)
    k = X.shape[1]
    return k / (k - 1) * (1 - X.var(0, ddof=1).sum() / X.sum(1).var(ddof=1))


def boot_ci(fn, X, B=2000):
    rng = np.random.default_rng(SEED)
    X = np.asarray(X, float)
    vals = [fn(X[rng.integers(0, len(X), len(X))]) for _ in range(B)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def item_rest(X):
    X = pd.DataFrame(X)
    tot = X.sum(1)
    return {c: float(np.corrcoef(X[c], tot - X[c])[0, 1]) if X[c].std() > 0 else np.nan for c in X.columns}


def tetrachoric(x, y):
    x = np.asarray(x, int); y = np.asarray(y, int)
    n11 = np.sum((x == 1) & (y == 1)); n10 = np.sum((x == 1) & (y == 0))
    n01 = np.sum((x == 0) & (y == 1)); n00 = np.sum((x == 0) & (y == 0))
    tab = np.array([n00, n01, n10, n11], float)
    if (tab == 0).any():
        tab = tab + 0.5
    n = tab.sum()
    p1 = (tab[2] + tab[3]) / n; p2 = (tab[1] + tab[3]) / n
    hx, hy = stats.norm.ppf(1 - p1), stats.norm.ppf(1 - p2)

    def nll(rho):
        p11 = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([-hx, -hy])
        p10 = p1 - p11; p01 = p2 - p11; p00 = 1 - p1 - p2 + p11
        pr = np.clip(np.array([p00, p01, p10, p11]), 1e-12, 1)
        return -(tab * np.log(pr)).sum()
    return optimize.minimize_scalar(nll, bounds=(-0.995, 0.995), method="bounded").x


def tetra_matrix(X):
    X = pd.DataFrame(X)
    cols = X.columns
    R = np.eye(len(cols))
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            R[i, j] = R[j, i] = tetrachoric(X.iloc[:, i], X.iloc[:, j])
    # smooth to nearest positive definite matrix if needed
    w, v = np.linalg.eigh(R)
    if w.min() < 1e-6:
        w = np.clip(w, 1e-4, None)
        R = v @ np.diag(w) @ v.T
        d = np.sqrt(np.diag(R)); R = R / np.outer(d, d)
    return pd.DataFrame(R, index=cols, columns=cols)


def parallel_analysis(X, n_iter=200):
    X = np.asarray(X, float)
    rng = np.random.default_rng(SEED)
    real = np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]
    sims = []
    for _ in range(n_iter):
        Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
        sims.append(np.sort(np.linalg.eigvalsh(np.corrcoef(Xp, rowvar=False)))[::-1])
    thr = np.percentile(np.array(sims), 95, axis=0)
    n_f = 0
    for a, b in zip(real, thr):
        if a > b:
            n_f += 1
        else:
            break
    return n_f, real, thr


def one_factor(R):
    fa = FactorAnalyzer(n_factors=1, rotation=None, method="minres", is_corr_matrix=True)
    fa.fit(R.values)
    lam = fa.loadings_[:, 0]
    if lam.sum() < 0:
        lam = -lam
    omega = lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum())
    resid = R.values - np.outer(lam, lam)
    np.fill_diagonal(resid, 0)
    k = len(lam)
    srmr = np.sqrt((resid[np.triu_indices(k, 1)] ** 2).mean())
    return pd.Series(lam, index=R.index), float(omega), float(srmr)


def irt_2pl(X):
    data = np.asarray(X, int).T  # items x persons
    est = twopl_mml(data)
    a, b = est["Discrimination"], est["Difficulty"]
    theta = ability_eap(data, b, a)
    grid = np.linspace(-4, 4, 161)
    P = 1 / (1 + np.exp(-a[:, None] * (grid[None, :] - b[:, None])))
    info = (a[:, None] ** 2 * P * (1 - P)).sum(0)
    return a, b, theta, grid, info


def analyse_scale(X, name, min_minority=0.02):
    X = X.copy()
    p = X.mean()
    zero_var = [c for c in X if X[c].std() == 0]
    sparse = [c for c in X if c not in zero_var and min(p[c], 1 - p[c]) < min_minority]
    Xv = X.drop(columns=zero_var)
    ir_all = item_rest(Xv)
    Xf = X.drop(columns=zero_var + sparse)  # for factor / IRT models
    R = tetra_matrix(Xf)
    ev = np.sort(np.linalg.eigvalsh(R.values))[::-1]
    lam, omega, srmr = one_factor(R)
    n_pa, real_ev, pa_thr = parallel_analysis(Xf.values)
    a, b, theta, grid, info = irt_2pl(Xf)
    items = pd.DataFrame({"item": X.columns, "pct_correct": 100 * p.values})
    items["zero_variance"] = items.item.isin(zero_var)
    items["sparse_lt2pct"] = items.item.isin(sparse)
    items["item_rest_r"] = items.item.map(ir_all)
    items["loading_1f"] = items.item.map(lam)
    items["irt_a"] = items.item.map(dict(zip(Xf.columns, a)))
    items["irt_b"] = items.item.map(dict(zip(Xf.columns, b)))
    summary = dict(
        scale=name, n_items_candidate=X.shape[1], n_zero_variance=len(zero_var), n_sparse=len(sparse),
        n_items_ge95=int((p >= 0.95).sum()), n_items_ge90=int((p >= 0.90).sum()),
        kr20=float(kr20(Xv)), kr20_ci=boot_ci(kr20, Xv.values),
        omega=omega, srmr_1f=srmr,
        eig1=float(ev[0]), eig2=float(ev[1]), eig_ratio=float(ev[0] / ev[1]),
        var_first=float(ev[0] / len(ev)), pa_factors=int(n_pa),
        item_rest_median=float(np.nanmedian(list(ir_all.values()))),
        item_rest_min=float(np.nanmin(list(ir_all.values()))), item_rest_max=float(np.nanmax(list(ir_all.values()))),
        n_item_rest_lt_020=int(sum(v < 0.20 for v in ir_all.values() if not np.isnan(v))),
        irt_info_peak_theta=float(grid[np.argmax(info)]), irt_info_peak=float(info.max()),
    )
    return items, summary, dict(grid=grid.tolist(), info=info.tolist()), theta, Xf.columns.tolist()


# ----------------------------------------------------------------------------- knowledge analysis
k_items, k_sum, k_info, k_theta, k_irt_items = analyse_scale(K, "knowledge")
# final scale = items with variance and positive discrimination (item-rest r >= 0.10)
keep_k = k_items.loc[(~k_items.zero_variance) & (k_items.item_rest_r >= 0.10), "item"].tolist()
drop_k = [c for c in K.columns if c not in keep_k]
Kf = K[keep_k]
k_pct = 100 * Kf.mean(1)
k_sum["n_items_final"] = len(keep_k)
k_sum["dropped_items"] = drop_k
k_sum["kr20_final"] = float(kr20(Kf)); k_sum["kr20_final_ci"] = boot_ci(kr20, Kf.values)
R_f = tetra_matrix(Kf.loc[:, [c for c in keep_k if min(K[c].mean(), 1 - K[c].mean()) >= 0.02]])
_, k_sum["omega_final"], k_sum["srmr_final"] = one_factor(R_f)
k_sum["pct_score_mean"] = float(k_pct.mean()); k_sum["pct_score_sd"] = float(k_pct.std())
k_sum["pct_score_median"] = float(k_pct.median()); k_sum["pct_score_iqr"] = [float(k_pct.quantile(.25)), float(k_pct.quantile(.75))]
k_sum["pct_at_max"] = float(100 * (k_pct == 100).mean())
k_sum["pct_ge80"] = float(100 * (k_pct >= 80).mean())
k_sum["pct_ge90"] = float(100 * (k_pct >= 90).mean())
k_sum["never_heard_n"] = int(never_heard.sum())

# ----------------------------------------------------------------------------- adherence items (frequencies)
a_items = pd.DataFrame({"item": A_bin0.columns, "pct_correct": 100 * A_bin0.mean().values})
a_items["domain"] = a_items.item.map(domains)

# ----------------------------------------------------------------------------- outcomes
own = A_bin0
twice_last = own["Dosed twice last year"] == 1
all_last = own["Took all doses last year"] == 1
dosed_now = own["Dosed this year"] == 1
adh_new = (twice_last & all_last & dosed_now).astype(int)
know_new = (k_pct >= 80).astype(int)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return [float(100 * (c - h)), float(100 * (c + h))]


outcomes = dict(
    knowledge_new=dict(n=int(know_new.sum()), pct=float(100 * know_new.mean()), ci=wilson(know_new.sum(), len(know_new))),
    adherence_new=dict(n=int(adh_new.sum()), pct=float(100 * adh_new.mean()), ci=wilson(adh_new.sum(), len(adh_new))),
    adherence_components=dict(twice_last=float(100 * twice_last.mean()), all_last=float(100 * all_last.mean()),
                              dosed_now=float(100 * dosed_now.mean()),
                              twice_and_all=float(100 * (twice_last & all_last).mean())),
    never_taken=int((own["Ever taken ivermectin"] == 0).sum()),
)
# alternative knowledge cut-offs for sensitivity
for cut in [70, 75, 85, 90]:
    outcomes[f"knowledge_ge{cut}"] = float(100 * (k_pct >= cut).mean())

# ----------------------------------------------------------------------------- validity checks
edu = raw["Educational_level"].astype(float)
sub = raw["Nameofsubdistrict"].astype(str).str.strip()
valid = {}
valid["know_vs_education_spearman"] = [float(x) for x in stats.spearmanr(edu, k_pct)]
for c, lab in [("AA", "relatives"), ("AB", "health_worker"), ("AC", "info_centre"), ("AD", "church_mosque")]:
    g1 = k_pct[raw[c] == 1]; g0 = k_pct[raw[c] == 0]
    valid[f"know_by_source_{lab}"] = dict(median_yes=float(g1.median()), median_no=float(g0.median()),
                                         mean_yes=float(g1.mean()), mean_no=float(g0.mean()),
                                         p=float(stats.mannwhitneyu(g1, g0).pvalue))
own_cols = [c for c in A_bin0 if domains[c] == "Own dosing"]
own_score = A_bin0[own_cols].sum(1)
valid["know_vs_own_dosing_spearman"] = [float(x) for x in stats.spearmanr(k_pct, own_score)]
valid["adh_new_by_know_new"] = {str(k): float(100 * adh_new[know_new == k].mean()) for k in [0, 1]}
valid["adh_new_by_know_new_p"] = float(stats.chi2_contingency(pd.crosstab(know_new, adh_new))[1])
valid["adh_new_by_education"] = {str(int(k)): float(100 * adh_new[edu == k].mean()) for k in sorted(edu.unique())}
valid["know_new_by_education"] = {str(int(k)): float(100 * know_new[edu == k].mean()) for k in sorted(edu.unique())}
valid["know_by_education_kw_p"] = float(stats.kruskal(*[k_pct[edu == k] for k in sorted(edu.unique())]).pvalue)


def icc1(y, g):
    df = pd.DataFrame({"y": y, "g": g}).dropna()
    groups = df.groupby("g")["y"]
    k = groups.ngroups; n = len(df)
    n0 = (n - (groups.size() ** 2).sum() / n) / (k - 1)
    msb = (groups.size() * (groups.mean() - df.y.mean()) ** 2).sum() / (k - 1)
    msw = ((df.y - groups.transform("mean")) ** 2).sum() / (n - k)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


valid["icc_subdistrict_knowledge_pct"] = icc1(k_pct, sub)
valid["icc_subdistrict_own_dosing"] = icc1(own_score, sub)
valid["icc_subdistrict_know_new"] = icc1(know_new, sub)
valid["icc_subdistrict_adh_new"] = icc1(adh_new, sub)
valid["by_subdistrict"] = {g: dict(n=int((sub == g).sum()), know_new=float(100 * know_new[sub == g].mean()),
                                   adh_new=float(100 * adh_new[sub == g].mean()),
                                   k_pct_mean=float(k_pct[sub == g].mean()))
                           for g in sorted(sub.unique())}

# ----------------------------------------------------------------------------- save
k_items.to_csv(OUT / "knowledge_items.csv", index=False)
a_items.to_csv(OUT / "adherence_items.csv", index=False)
json.dump(dict(knowledge=k_sum, outcomes=outcomes, validity=valid,
               knowledge_final_items=keep_k),
          open(OUT / "measurement_summary.json", "w"), indent=2, default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o))
json.dump(dict(knowledge=k_info), open(OUT / "irt_information.json", "w"))
pd.DataFrame({"know_pct": k_pct, "know_new": know_new, "adh_new": adh_new, "know_theta": k_theta,
              "own_dosing_score": own_score}
             ).to_csv(OUT / "outcomes.csv", index=False)
print(json.dumps(dict(knowledge=k_sum), indent=1, default=str)[:6000])
print(json.dumps(outcomes, indent=1, default=str))
print(json.dumps(valid, indent=1, default=str))
