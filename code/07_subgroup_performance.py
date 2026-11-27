"""TRIPOD+AI items 14 and 23a: performance of the adherence models in key
sociodemographic subgroups and sub-districts, computed from the averaged
out-of-fold predictions of the repeated nested cross-validation (script 02)."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

RES = Path(__file__).resolve().parents[1] / "results"
a = pd.read_csv(RES / "ml" / "analytic_data.csv")
p = pd.read_csv(RES / "ml" / "cv_predictions.csv")
p = p[(p.analysis == "primary") & (p.outcome == "adherence")]

groups = {
    "Sex": {"Female": a.male == 0, "Male": a.male == 1},
    "Age": {"18–30 years": a.age <= 30, "31–60 years": a.age > 30},
    "Education": {"None to JHS": a.education <= 2, "SHS or tertiary": a.education >= 3},
    "Sub-district": {s: a.subdistrict == s for s in ["Kumawu", "Woraso", "Oyoko", "Bira Onwam"]},
}
rng = np.random.default_rng(2024)


def boot_auc(y, s, B=2000):
    y, s = np.asarray(y), np.asarray(s)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    v = [roc_auc_score(np.r_[np.ones(len(i1)), np.zeros(len(i0))],
                       np.r_[s[rng.choice(i1, len(i1))], s[rng.choice(i0, len(i0))]]) for _ in range(B)]
    return np.percentile(v, [2.5, 97.5])


rows = []
for model in ["k-nearest neighbours", "Logistic regression"]:
    m = p[p.model == model].set_index("row").sort_index()
    for g, subs in groups.items():
        for name, mask in subs.items():
            idx = a.index[mask.values]
            y, s = m.loc[idx, "y"].values, m.loc[idx, "p"].values
            r = dict(model=model, group=g, subgroup=name, n=len(y), events=int(y.sum()),
                     observed=y.mean(), predicted=s.mean())
            if 0 < y.sum() < len(y):
                r["auc"] = roc_auc_score(y, s)
                r["lo"], r["hi"] = boot_auc(y, s)
            rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(RES / "ml" / "subgroup_performance.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3))
