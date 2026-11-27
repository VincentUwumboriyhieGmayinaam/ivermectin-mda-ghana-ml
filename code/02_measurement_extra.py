#!/usr/bin/env python3
"""Final-scale psychometrics for Table 3 and the outcome-by-characteristic table (Supplementary Table S3).
Usage: python3 02_measurement_extra.py <data.dta> <measurement_dir>
"""
import sys, json, runpy, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
DATA, MEAS = Path(sys.argv[1]), Path(sys.argv[2])
# re-use the item construction and helper functions of 01_measurement.py without re-running its analysis
src = open(Path(__file__).with_name("01_measurement.py")).read()
head = src.split("# ----------------------------------------------------------------------------- knowledge analysis")[0]
ns = {"__name__": "helpers"}
sys_argv = sys.argv
sys.argv = [sys_argv[0], str(DATA), str(MEAS)]
exec(compile(head, "01_measurement_head", "exec"), ns)
sys.argv = sys_argv
K, A_bin0, raw = ns["K"], ns["A_bin0"], ns["raw"]
summ = json.load(open(MEAS / "measurement_summary.json"))
keep = summ["knowledge_final_items"]
Kf = K[keep]
out = {}
# final knowledge scale
p = Kf.mean()
Xf = Kf[[c for c in keep if min(p[c], 1 - p[c]) >= 0.02]]
R = ns["tetra_matrix"](Xf)
ev = np.sort(np.linalg.eigvalsh(R.values))[::-1]
n_pa, _, _ = ns["parallel_analysis"](Xf.values)
ir = ns["item_rest"](Kf)
a, b, theta, grid, info = ns["irt_2pl"](Xf)
out["knowledge_final"] = dict(n_items=len(keep), n_ge90=int((p >= 0.90).sum()), n_ge95=int((p >= 0.95).sum()),
                              eig_ratio=float(ev[0] / ev[1]), pa_factors=int(n_pa),
                              item_rest_median=float(np.median(list(ir.values()))),
                              item_rest_min=float(min(ir.values())), item_rest_max=float(max(ir.values())),
                              irt_peak_theta=float(grid[np.argmax(info)]),
                              irt_a_median=float(np.median(a)), irt_b_median=float(np.median(b)),
                              n_irt_items=int(Xf.shape[1]))
aware = raw["X1"] == 1
Ka = Kf[aware].drop(columns=["Heard of onchocerciasis"])
pa_ = 100 * Ka.mean(axis=1)
out["knowledge_aware"] = dict(n=int(aware.sum()), kr20=float(ns["kr20"](Ka)), kr20_ci=ns["boot_ci"](ns["kr20"], Ka.values),
                              mean=float(pa_.mean()), median=float(pa_.median()), pct_max=float(100 * (pa_ == 100).mean()),
                              pct_ge80=float(100 * (pa_ >= 80).mean()), n_items=int(Ka.shape[1]))
m = pd.read_csv(MEAS / "outcomes.csv")
inad = m.know_new == 0
out["inadequate_knowledge_composition"] = dict(n=int(inad.sum()), never_heard=int((inad & ~aware).sum()),
                                               aware=int((inad & aware).sum()))
json.dump(out, open(MEAS / "measurement_extra.json", "w"), indent=2)
print(json.dumps(out, indent=1))

# ----------------------------------------------------------------------------- Supplementary Table S3
def chisq(tab, n_perm=10000, seed=2025):
    tab = tab.loc[(tab.sum(axis=1) > 0), (tab.sum(axis=0) > 0)]
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return np.nan
    chi2, pv, dof, exp = stats.chi2_contingency(tab.values, correction=False)
    if (exp < 5).any():
        rng = np.random.default_rng(seed)
        rows = np.repeat(np.arange(tab.shape[0]), tab.sum(axis=1).values)
        cols = np.repeat(np.arange(tab.shape[1]), tab.sum(axis=0).values)
        cnt = 0
        for _ in range(n_perm):
            t = np.zeros(tab.shape)
            np.add.at(t, (rows, rng.permutation(cols)), 1)
            e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
            cnt += ((t - e) ** 2 / e).sum() >= chi2 - 1e-12
        return (cnt + 1) / (n_perm + 1)
    return pv


lab = {
    "Age": ("Age group (years)", {1: "18–20", 2: "21–30", 3: "31–40", 4: "Above 40"}),
    "S_Whatisyoursex": ("Sex", {1: "Female", 2: "Male"}),
    "S_Whatisyourethnicity": ("Ethnicity", {1: "Akan", 2: "Ewe", 3: "Ga", 4: "Northerner", 5: "Other"}),
    "Educational_level": ("Educational level", {1: "No formal education", 2: "Primary", 3: "J.H.S", 4: "S.H.S", 5: "Tertiary"}),
    "Marital_status": ("Marital status", {1: "Single", 2: "Married"}),
    "S_Doyouhavechildren": ("Have children", {1: "No", 2: "Yes"}),
    "Religion": ("Religion", {1: "Christianity", 2: "Islamic", 3: "Traditional"}),
    "Occupation_status": ("Employment status", {1: "Unemployed", 2: "Employed", 3: "Others"}),
    "Monthly_Income": ("Average monthly income (GH₵)", {1: "0–500", 2: "501–1000", 3: "1001–1500", 4: "1501–2000", 5: "Above 2000"}),
    "Nameofsubdistrict": ("Sub-district", None),
}
t = raw.copy()
t["Nameofsubdistrict"] = t["Nameofsubdistrict"].astype(str).str.strip()
for c in ["know_new", "adh_new"]:
    t[c] = m[c].values
rows = []
for var, (title, levels) in lab.items():
    s = t[var]
    lv = levels if levels is not None else {k: k for k in ["Kumawu", "Woraso", "Oyoko", "Bira Onwam"]}
    ps = {c: chisq(pd.crosstab(s, t[c])) for c in ["know_new", "adh_new"]}
    rows.append(dict(variable=title, level="", n="", **{f"p_{c}": ps[c] for c in ps}))
    for code, name in lv.items():
        mm = s == code
        if mm.sum() == 0:
            continue
        r = dict(variable=title, level=name, n=int(mm.sum()))
        for c in ["know_new", "adh_new"]:
            r[f"{c}_n"] = int(t.loc[mm, c].sum()); r[f"{c}_pct"] = 100 * t.loc[mm, c].mean()
        rows.append(r)
pk = {c: chisq(pd.crosstab(t["know_new"], t[c])) for c in ["adh_new"]}
rows.append(dict(variable="Knowledge (adequate vs inadequate)", level="", n="", p_adh_new=pk["adh_new"]))
for code, name in {0: "Inadequate", 1: "Adequate"}.items():
    mm = t["know_new"] == code
    rows.append(dict(variable="Knowledge (adequate vs inadequate)", level=name, n=int(mm.sum()),
                     adh_new_n=int(t.loc[mm, "adh_new"].sum()), adh_new_pct=100 * t.loc[mm, "adh_new"].mean()))
pd.DataFrame(rows).to_csv(MEAS / "tableS3_outcomes_by_characteristics.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())
