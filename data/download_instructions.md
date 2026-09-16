# IEEE-CIS dataset

Download the Kaggle [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data)
files and place them under `backend/data/raw/` (this path is gitignored — do
not commit the data).

Expected files:

- `train_transaction.csv` (required for the real-data training path)
- `train_identity.csv` (optional; not consumed by the current feature set)

Notes:

- `TransactionDT` in this file is seconds since ~2017-12-01, not unix epoch.
  The loader adds `DT_REFERENCE` (default `1512086400`) so temporal features are
  correct.
- `TRAIN_ROWS` caps how many rows are loaded (default 200000; set `0` for all
  ~590k).
- If the CSV is absent, training falls back to a seeded synthetic stream with
  the same feature contract, so the project runs out of the box. After dropping
  in the CSV, re-run `python -m app.scripts.train_model` to upgrade the model.
