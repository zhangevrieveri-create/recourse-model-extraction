#!/usr/bin/env bash
# Corrections to Section 6 (S1, recourse versus decisions) and Section 7 (same comparison on the card data; group-difference intervals).
# Usage: bash run_fix.sh        every step resumes: finished tasks stored under results/fix_2026-12-22/ are skipped
# honest_person.py and boot_groups.py check themselves against results/emp/runs_emp.jsonl, results/emp_supp/runs_supp.jsonl and the honest_draws folders,
# which come from the original runs (emp/run_emp.py, emp/run_supp.py).
set -e
cd "$(dirname "$0")"; PY="${PYTHON:-python3}"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PY" exp4_real.py 0 20; "$PY" exp4_sim.py 0 20; "$PY" summarize_exp4.py
for s in lin linC net tree; do "$PY" honest_person.py $s 0 20; done
"$PY" boot_groups.py lin,net,tree,linC
"$PY" make_figs.py real,sim
