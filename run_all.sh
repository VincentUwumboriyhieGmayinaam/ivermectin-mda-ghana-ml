#!/usr/bin/env bash
# Reproduce all analyses from the de-identified dataset. Run from the repository root.
set -euo pipefail
DATA=data/ivermectin_mda_sekyere_kumawu_deidentified.dta
python3 code/01_measurement.py        "$DATA" results/measurement
python3 code/02_measurement_extra.py  "$DATA" results/measurement
python3 code/03_ml_nested.py          "$DATA" results/measurement results/ml          # ~30-60 min on 4 cores
python3 code/04_figures_descriptive.py "$DATA" results/measurement figures
python3 code/05_figures_ml.py         results/ml figures
python3 code/06_cluster_analyses.py   results/ml
python3 code/07_subgroup_performance.py results
# Optional, several hours: Bayesian hyper-parameter tuning sensitivity analysis (Table S4b)
if [[ "${RUN_EXTENDED_TUNING:-0}" == "1" ]]; then python3 code/08_extended_tuning.py results/ml; fi
