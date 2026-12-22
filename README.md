# Algorithmic Recourse and Model Extraction in Lending

Replication code, summary results, and public benchmark datasets for:

> **Algorithmic Recourse and Model Extraction in Lending**  
> Qinming Zhang (School of Statistics, University of International Business and Economics)

## Setup

All paths are relative to the repository root. Install Python dependencies (tested on Python 3.12):

```bash
pip install -r requirements.txt
```

On Windows, set `PYTHONUTF8=1` before running scripts.

## Seeds

Base seed `SEED = 20261202` (`03_code/sim/lib.py`). World `w` uses `SEED + w`, and replication `rep` uses `(SEED + w) * 1000 + rep`.

## Directory Layout

- `03_code/sim/`: Simulation library (`lib.py`), runner (`run_sim.py`), batch scripts, and aggregation (`analyze_full.py`).
- `03_code/emp/`: Empirical runners and summarizers for the Taiwanese credit card dataset (`run_emp.py`, `run_supp.py`) and German credit dataset (`run_german.py`).
- `03_code/fix_2026-12-22/`: Unseen-applicant recourse-vs-decisions evaluation (`exp4_real.py`, `exp4_sim.py`, `summarize_exp4.py`), applicant-level fixed-model bootstrap for group gaps (`honest_person.py`, `boot_groups.py`), refit/coverage checks (`boot_refit.py`, `cover_fast.py`), and updated figure builder (`make_figs.py`).
- `03_code/figs/`: Table and figure generation scripts.
- `03_code/results/`: Precomputed summary tables (CSV) and updated figures (`results/fix_2026-12-22/figures/`). Large replication-level `.jsonl` logs (`runs_*.jsonl`, `exp4_*/part_*.jsonl`, `honest_draws/`) are omitted to keep the repository lightweight and can be regenerated with the runners below.
- `03_code/data/`: Derived CSV files for UCI Credit Card Default (ID 350, CC BY 4.0) and Statlog German Credit (ID 144, CC BY 4.0) with English `DATA_README.md` provenance notes.
- `04_draft/`: Generated LaTeX tables (`tables/`) and publication figures (`figures/`).

## Reproducing Results

Run from `03_code/`:

| Step | Command | Output |
|---|---|---|
| Simulations (S1, S2, S3) | `bash sim/run_linear_batch.sh`, `bash sim/run_nonlinear_batch.sh`, `python sim/analyze_full.py` | `results/sim/` |
| Taiwanese credit card (linear, NN, GBDT) | `python emp/run_emp.py data/uci350/derived/default_of_credit_card_clients.csv --only lin` (and `--only net,tree`), then `python emp/summarize_emp.py` | `results/emp/` |
| Blind-attribute & large-$N$ checks | `python emp/run_supp.py data/uci350/derived/default_of_credit_card_clients.csv --part C,bigN`, then `python emp/summarize_supp.py` | `results/emp_supp/` |
| German credit benchmark | `python emp/run_german.py data/uci144/derived/german_credit.csv`, then `python emp/summarize_german.py` | `results/emp_german/` |
| Unseen-applicant agreement & applicant-level bootstrap | `cd fix_2026-12-22 && bash run_fix.sh` | `results/fix_2026-12-22/` |
| Regenerate LaTeX tables from stored summaries | `python figs/make_tables.py results ../04_draft/tables` (and `make_online_tables.py`, `make_supp_tables.py`, `make_german_table.py`, `make_table_emp_nonlinear.py`) | `04_draft/tables/` |
| Regenerate figures from stored summaries | `python figs/make_paper_figs.py results ../04_draft/figures` and `python fix_2026-12-22/make_figs.py real,sim` | `04_draft/figures/` |

## License

Code is released under the MIT License. Both UCI datasets (ID 350 and ID 144) are redistributed under CC BY 4.0 with attribution in `03_code/data/*/DATA_README.md`.
