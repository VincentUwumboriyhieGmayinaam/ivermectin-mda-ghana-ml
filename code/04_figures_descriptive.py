#!/usr/bin/env python3
"""Figures 1-3: knowledge (criterion-scored), sources of information and behavioural adherence.
Usage: python3 04_figures_descriptive.py <data.dta> <measurement_dir> <out_dir>
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA, MEAS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})

with pd.io.stata.StataReader(DATA) as r:
    raw = r.read(convert_categoricals=False)
m = pd.read_csv(MEAS / "outcomes.csv")
info = json.load(open(MEAS / "irt_information.json"))
sub = raw["Nameofsubdistrict"].astype(str).str.strip()
order = ["Kumawu", "Woraso", "Oyoko", "Bira Onwam"]
order = [g for g in order if g in set(sub)] + sorted(set(sub) - set(order))
aware = raw["X1"] == 1


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def title(ax, t):
    ax.set_title(t, loc="left", fontsize=9, fontweight="bold", color=INK)


def pct_bars(ax, labels, ks, ns, color, horizontal=False):
    v = [100 * k / n for k, n in zip(ks, ns)]
    ci = [wilson(k, n) for k, n in zip(ks, ns)]
    err = np.array([[a - lo for a, (lo, hi) in zip(v, ci)], [hi - a for a, (lo, hi) in zip(v, ci)]])
    xs = np.arange(len(labels))
    if horizontal:
        ax.barh(xs, v, 0.6, color=color, xerr=err, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
        for x, a, (lo, hi) in zip(xs, v, ci):
            ax.text(hi + 1.5, x, f"{a:.1f}%", va="center", fontsize=7.5, color=INK)
        ax.set_yticks(xs); ax.set_yticklabels(labels); ax.invert_yaxis()
        ax.set_xlim(0, 115); ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color=GRID, lw=0.6)
    else:
        ax.bar(xs, v, 0.6, color=color, yerr=err, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
        for x, a, (lo, hi) in zip(xs, v, ci):
            ax.text(x, hi + 1.5, f"{a:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


sublab = [f"{g.replace(' ', chr(10))}\n(n={int((sub == g).sum())})" for g in order]

# ------------------------------------------------------------------ Figure 1: knowledge
fig = plt.figure(figsize=(7.2, 5.4), dpi=300)
gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.32)
ax = fig.add_subplot(gs[0, :])
bins = np.arange(0, 101, 100 / 31) - 1e-9
bins[-1] = 100.01
k = m["know_pct"].values
ax.hist([k[aware.values], k[~aware.values]], bins=bins, stacked=True, color=[BLUE, GREY], rwidth=0.85,
        label=[f"Had heard of onchocerciasis (n={int(aware.sum())})",
               f"Had never heard of onchocerciasis (n={int((~aware).sum())})"])
ax.axvline(80, color=ORANGE, lw=1.2, ls=(0, (3, 2)))
ax.text(79, ax.get_ylim()[1] * 0.92, "adequate knowledge\n(≥80% correct)", ha="right", va="top", fontsize=7, color=INK)
ax.set_xlabel("Knowledge score (% of 31 items answered correctly)")
ax.set_ylabel("Participants")
ax.legend(loc="upper left", fontsize=7)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
title(ax, "A  Distribution of knowledge scores (n = 423)")

ax = fig.add_subplot(gs[1, 0])
kn = m["know_new"]
pct_bars(ax, sublab, [int(kn[sub == g].sum()) for g in order], [int((sub == g).sum()) for g in order], BLUE)
ax.set_ylabel("Adequate knowledge (%)")
title(ax, "B  Adequate knowledge, by sub-district")

ax = fig.add_subplot(gs[1, 1])
g = np.array(info["knowledge"]["grid"])
ti = np.array(info["knowledge"]["info"])
ax.plot(g, ti, color=BLUE, lw=2)
ax.axvspan(0, g.max(), color=GRID, alpha=0.5, lw=0)
pk = g[np.argmax(ti)]
ax.text(pk + 0.3, ti.max() * 0.97, f"peak at θ = {pk:.1f}", fontsize=7, color=INK, va="top")
ax.text(g.max() / 2, ti.max() * 0.35, "little information\nabove the\nsample average", fontsize=7, color=INK2, ha="center")
ax.set_xlabel("Latent knowledge θ (SD units; 0 = sample average)")
ax.set_ylabel("Test information")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
title(ax, "C  Test information of the scale (2PL IRT)")
fig.savefig(OUT / "fig1_knowledge.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ Figure 2: sources of information
src = [("Health worker or volunteer", "AB"), ("Community information centre", "AC"),
       ("Relatives", "AA"), ("Church or mosque", "AD")]
d = raw.loc[aware & raw["AB"].notna()]
n = len(d)
fig, ax = plt.subplots(figsize=(6.2, 2.4), dpi=300)
pct_bars(ax, [s for s, _ in src], [int(d[c].sum()) for _, c in src], [n] * len(src), BLUE, horizontal=True)
ax.set_xlabel(f"Participants who had heard of onchocerciasis and answered (%; n = {n})")
fig.savefig(OUT / "fig2_sources.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ Figure 3: adherence
lab = {"A_Ever_takenIver": "Ever taken ivermectin", "A_times_doselastyear": "Dosed twice last year",
       "A_took_alldoselyear": "Took all doses offered\nlast year", "A_Dosed_withverdrug": "Dosed in this year's round"}
comp = pd.DataFrame({v: (raw[c].fillna(0) == 1).astype(int) for c, v in lab.items()})
comp["Complete adherence\n(all three rounds)"] = m["adh_new"].values
N = len(raw)
fig = plt.figure(figsize=(7.2, 3.0), dpi=300)
gs = fig.add_gridspec(1, 2, wspace=0.6, width_ratios=[1.1, 1])
ax = fig.add_subplot(gs[0, 0])
cols = list(comp.columns)
pct_bars(ax, cols, [int(comp[c].sum()) for c in cols], [N] * len(cols), BLUE, horizontal=True)
ax.get_children()[len(cols) - 1].set_color(ORANGE)
ax.set_xlabel(f"Participants (%; n = {N})")
title(ax, "A  Components of adherence")
ax = fig.add_subplot(gs[0, 1])
an = m["adh_new"]
pct_bars(ax, sublab, [int(an[sub == g].sum()) for g in order], [int((sub == g).sum()) for g in order], ORANGE)
ax.set_ylabel("Complete adherence (%)")
title(ax, "B  Complete adherence, by sub-district")
fig.savefig(OUT / "fig3_adherence.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

summary = dict(
    sources={s: dict(k=int(d[c].sum()), n=n, pct=round(100 * d[c].mean(), 1)) for s, c in src},
    components={c.replace("\n", " "): round(100 * comp[c].mean(), 1) for c in cols},
    know_by_sub={g: round(100 * kn[sub == g].mean(), 1) for g in order},
    adh_by_sub={g: round(100 * an[sub == g].mean(), 1) for g in order},
    know_mean_all=round(float(k.mean()), 1), know_sd_all=round(float(k.std()), 1),
    know_median_all=round(float(np.median(k)), 1),
    know_q1=round(float(np.percentile(k, 25)), 1), know_q3=round(float(np.percentile(k, 75)), 1),
    know_mean_aware=round(float(k[aware.values].mean()), 1), know_mean_never=round(float(k[~aware.values].mean()), 1),
    know_max_never=round(float(k[~aware.values].max()), 1),
    pct_full_score=round(100 * float((k >= 99.99).mean()), 1),
)
json.dump(summary, open(MEAS / "descriptive_figures.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
