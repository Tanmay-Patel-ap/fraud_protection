# Unified Fraud Detection System

A single-screen fraud detector for emails, SMS, messages, and transaction/claim JSON—no fraud-type selection needed.

## Current Version (v1.0)
- **Unified input**: paste text/JSON or drag-and-drop `.csv`, `.json`, `.txt`, `.md`, `.doc`, or `.docx` files.
- **Batch scanning**: analyzes up to 100 rows from `.csv`/`.json` arrays with CSV export (`fraud_results.csv`).
- **Auto type & confidence**: returns `FRAUD`/`SAFE`, verdict confidence, likely fraud type (`sms_scam`, `email_phishing`, `credit_card_fraud`, `ecommerce_fraud`, `insurance_fraud`), and a confidence breakdown.
- **Explainable output**: highlights trigger words inline and shows top drivers via Input × Gradient.
- **Custom NumPy models**: from-scratch `AdaGradMLP` and `AdaGradSoftmax` with `TruncatedSVD` (`3000 → 128`) on text and PCA (`V1`–`V28`) on card data. `scikit-learn` is used only for preprocessing, splitting, and metrics.
- **Easy setup**: `build.py` handles setup, training, and checks; `run.py` waits for the server before opening the browser (`Dockerfile` included).

## Quick Start
1. Put the CSV files in `data/`.
2. Run setup, training, and checks once:
   ```powershell
   python build.py
   ```
3. Start the app (opens your browser only after the server is ready):
   ```powershell
   python run.py
   ```
   App URL: `http://127.0.0.1:8000` (Swagger docs at `/docs`).

### Datasets
Raw datasets are excluded from Git (`creditcard.csv` exceeds GitHub's 100 MB limit). Download and drop the unzipped CSVs into `data/` (`build.py` automatically sorts them into the subfolders below):

| Domain | Dataset Link | Expected Path | Approx. Size |
| :--- | :--- | :--- | ---: |
| **SMS Spam** | https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset | `data/messages/spam.csv` | 0.5 MB |
| **Phishing Emails** | https://www.kaggle.com/datasets/subhajournal/phishingemails | `data/messages/Phishing_Email.csv` | 50 MB |
| **Credit Card Fraud** | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud | `data/credit_card/creditcard.csv` | 144 MB |
| **E-Commerce Fraud** | https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce | `data/ecommerce/Fraud_Data.csv` | 15 MB |
| **Insurance Claims** | https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection | `data/insurance/fraud_oracle.csv` | 3.5 MB |

```powershell
kaggle datasets download -d uciml/sms-spam-collection-dataset -p data/messages/ --unzip
kaggle datasets download -d subhajournal/phishingemails -p data/messages/ --unzip
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/credit_card/ --unzip
kaggle datasets download -d vbinh002/fraud-ecommerce -p data/ecommerce/ --unzip
kaggle datasets download -d shivamb/vehicle-claim-fraud-detection -p data/insurance/ --unzip
```

## Manual Commands
```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.text_train
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

## Docker
```powershell
docker build -t fraud-detector .
docker run -p 8000:8000 fraud-detector
```

## API Endpoints
- `GET /` — single-screen unified detector UI (no fraud-type picker)
- `GET /health` — readiness status for both models
- `GET /info` — metrics, SVD variance, thresholds, and type-classifier accuracies
- `POST /analyze` — accepts `{"input": "<any message or JSON record>"}` and returns `verdict`, `is_fraud`, `fraud_probability`, `confidence`, `risk_level`, `fraud_type`, `closest_type`, `fraud_type_confidence`, `type_breakdown`, `threshold`, `dim_reduction`, and `top_reasons`
- `POST /analyze/file` — accepts base64-encoded `.csv`, `.json`, `.txt`, `.md`, `.doc`, or `.docx` files (single verdict or batch summary up to 100 rows)
