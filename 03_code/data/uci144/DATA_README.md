# Dataset Provenance: Statlog (German Credit Data) (UCI ID 144)

- Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Citation: Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77
- Dimensions: 1,000 clients, 20 attributes, no missing values (700 good, 300 bad credit risks).

## Conversion & Feature Set

`derived/german_credit.csv` (SHA-256 `4ffd43343e8bb746ec2de781e6e0a75cbab8fbc9de684fdfe29de895fdd5c755`) adds column headers `A1`--`A20` and `CLASS` to `german.data` via `03_code/emp/german_convert.py`. In `03_code/emp/run_german.py`, 3 loan-term attributes are changeable (`log(A5)` credit amount, `A2` duration in months, `A8` installment rate) and 11 attributes are fixed (`A11`, `A34`, `A61`, `A7`, `A13`, `A92`, `A152`, `A121`, `A141/A142`, `A16`, `A192`), chosen so the rejected-applicant pool has full column rank in all 20 splits (mean out-of-sample AUC 0.733).
