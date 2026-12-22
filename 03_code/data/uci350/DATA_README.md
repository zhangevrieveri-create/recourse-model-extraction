# Dataset Provenance: Default of Credit Card Clients (UCI ID 350)

- Source: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Citation: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
- Reference paper: Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.
- Dimensions: 30,000 clients, 23 features, no missing values, 6,636 defaults (22.12%).

## Conversion

The included `derived/default_of_credit_card_clients.csv` (2,897,296 bytes, SHA-256 `1b3c12230a6a9448e17f688a04fae434e20d0014bdc61b2d1fd75d8e28904c4e`) was converted directly from the original UCI `.xls` workbook using the standard-library parser `03_code/emp/xls_to_csv.py`. Unlisted category codes in `EDUCATION` (0, 5, 6) and `MARRIAGE` (0) are grouped into "Other", and repayment status values `<= 0` are coded as non-delinquent.
