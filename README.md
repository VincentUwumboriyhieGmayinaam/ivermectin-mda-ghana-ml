# Predicting incomplete adherence to ivermectin mass drug administration for onchocerciasis in Ghana using machine learning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24608647.svg)](https://doi.org/10.5281/zenodo.24608647)

This repository has the analysis code and a de-identified dataset for the manuscript *Predicting incomplete
adherence to ivermectin mass drug administration for onchocerciasis in Ghana using machine learning: a
cross-sectional study*, submitted to PLOS Neglected Tropical Diseases.

**Authors:** Vincent Uwumboriyhie Gmayinaam, Solomon Alhassan Yabila, Patrick Elorm Dzissem, Rukaya Dongu Kamaldeen,
Leonard Edem Quarshie, Christopher Tetteh Odopey, Alfred Kwesi Manyeh

**Contact:** Vincent Uwumboriyhie Gmayinaam, vugmayinaam@uhas.edu.gh (ORCID 0000-0001-6997-1903)

## Study

The data come from a community-based cross-sectional survey of 423 adults aged 18–60 years. The survey covered all four
sub-districts of Sekyere Kumawu District, Ashanti Region, Ghana (Kumawu, Woraso, Oyoko and Bira Onwam) and ran from
September to November 2022.

| Measure | Definition |
|---|---|
| Knowledge score | Percentage of 31 knowledge items answered correctly. Questions skipped by participants who had never heard of onchocerciasis score 0. Incorrect options of multiple-response questions score 1 when the question was answered and the option was not chosen. |
| Adequate knowledge | Knowledge score of at least 80% |
| Complete adherence | Dosed twice and took all doses offered in the previous year, and dosed in the current year's round |
| ML outcomes | Incomplete adherence (n = 423; primary); lower knowledge, defined as a below-median knowledge score among the 391 participants who had heard of onchocerciasis (secondary) |

Seven algorithms were compared:
- logistic regression (elastic net)
- decision tree
- random forest
- XGBoost
- support vector machine
- k-nearest neighbours
- naive Bayes

Models were developed with repeated nested cross-validation (5 × 5 outer folds, 5-fold inner tuning). They were
interpreted with out-of-fold SHAP values and also tested by leaving out one sub-district at a time. Reporting follows
STROBE and TRIPOD+AI.

## Repository structure

```
data/      de-identified dataset (.dta and .csv), codebook.csv, data licence
code/      analysis scripts, numbered in run order
results/   outputs used in the manuscript (measurement/ and ml/, including fitted models)
figures/   Figures 1-6 and S1-S2 of the manuscript
run_all.sh reproduces results/ and figures/ from the data
```

| Script | Purpose | Manuscript |
|---|---|---|
| `01_measurement.py` | Scores the knowledge items; reliability, dimensionality and 2PL IRT of the knowledge scale; outcomes; known-groups validity; intraclass correlation by sub-district | Table 3, Table S1 |
| `02_measurement_extra.py` | Final-scale statistics; outcomes by participant characteristics | Table 3, Table S3 |
| `03_ml_nested.py` | Repeated nested cross-validation of seven algorithms; sensitivity analysis without sub-district; final models | Table 4, Tables S4a, S5 |
| `04_figures_descriptive.py` | Knowledge, sources of information and adherence figures | Figs 1–3 |
| `05_figures_ml.py` | ROC curves, SHAP summary and dependence plots, calibration | Figs 4–6, S1–S2 |
| `06_cluster_analyses.py` | Leave-one-sub-district-out validation; sub-district fixed-effects model | Tables S6a–S6b |
| `07_subgroup_performance.py` | Performance by sex, age, education and sub-district | Table S7 |
| `08_extended_tuning.py` | Optional: Bayesian (Optuna) hyper-parameter tuning sensitivity analysis | Table S4b |

## Reproducing the analysis

```bash
pip install -r requirements.txt
bash run_all.sh                          # about 1 hour on 2 CPU cores
RUN_EXTENDED_TUNING=1 bash run_all.sh    # also reruns Table S4b (several hours)
```

Random seeds are fixed (seed 2025). Running `run_all.sh` on the de-identified dataset reproduces the published results.

## De-identification

The dataset contains no names. The following were removed before release:
- GPS coordinates
- interview start and end dates and submission timestamps
- KoboToolbox record identifiers
- a free-text occupation field
- the summed questionnaire scores computed in the field database

A sequential `participant_id` was added. Sub-district is retained because it is an analysis variable. Please do not
attempt to re-identify participants.

## Ethics

The study was approved by the University of Health and Allied Sciences Research Ethics Committee (UHAS-REC B.10 [178] 21-22), and all participants
gave written informed consent.

## Licence and citation

- Code: MIT licence (`LICENSE`)
- Data: CC BY 4.0 (`data/LICENSE-DATA.md`)

Please cite the archived release on Zenodo, https://doi.org/10.5281/zenodo.24608647 (see `CITATION.cff`), and the associated article once
published.
