# Fraud Detection System

A local, multi-domain fraud detection pipeline for tabular datasets. It currently covers **Payments & Banking** (`credit_card`), **E-Commerce** (`ecommerce`), and **Insurance Claims** (`insurance`), plus a `custom` mode for any other CSV.

Currently at `v0.1` — data loading, leakage-free preprocessing, and EDA are done. Training, tuning, explainability, and serving come next.

## Design Choices
- Split data before fitting imputers, scalers, encoders, or resamplers.
- Match the split to the domain: chronological (`time_col`), grouped (`group_col`), or stratified random.
- Evaluate on **AUPRC** (`average_precision_score`), not Accuracy.
- Keep source code lean and comment-free, with `data/`, `models/`, `documentation/`, and `reports/` gitignored.
- Run everything locally on CPU / 4 GB GPU (no paid cloud or APIs).

## Quick Start
1. Drop the CSV files into `data/` (flat or inside `data/<domain>/` — `run.py` sorts them automatically).
2. Double-click `run.py` or run:
   ```powershell
   python run.py
   ```

`run.py` creates `.venv`, installs `requirements.txt`, organizes `data/`, and runs EDA for every dataset it finds. Plots are saved under `reports/<domain>/`.

### Datasets
- **Credit Card**: `mlg-ulb/creditcardfraud` -> `data/credit_card/creditcard.csv`
- **E-Commerce**: `vbinh002/fraud-ecommerce` -> `data/ecommerce/Fraud_Data.csv`
- **Insurance**: `shivamb/vehicle-claim-fraud-detection` -> `data/insurance/fraud_oracle.csv`

```powershell
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/credit_card/ --unzip
kaggle datasets download -d vbinh002/fraud-ecommerce -p data/ecommerce/ --unzip
kaggle datasets download -d shivamb/vehicle-claim-fraud-detection -p data/insurance/ --unzip
```

## Manual EDA Commands
```powershell
.\.venv\Scripts\python.exe -m src.eda --domain credit_card
.\.venv\Scripts\python.exe -m src.eda --domain ecommerce
.\.venv\Scripts\python.exe -m src.eda --domain insurance
```

For your own CSV:
```powershell
.\.venv\Scripts\python.exe -m src.eda --domain custom --data path/to/file.csv --target is_fraud
```

Extra flags: `--positive-label`, `--ignore-labels`, `--drop-cols`, `--time-col`, `--group-col`, `--sample-rows`.
