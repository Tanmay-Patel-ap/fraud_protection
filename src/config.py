from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
MODEL_PATH = MODELS_DIR / "fraud_model.joblib"
TEXT_MODEL_PATH = MODELS_DIR / "text_fraud_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
TEXT_METRICS_PATH = REPORTS_DIR / "text_metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_VERSION = "2.3.0"
TEXT_MAX_FEATURES = 3000
TEXT_SVD_COMPONENTS = 128

PCA_COLS = [f"V{i}" for i in range(1, 29)]
NUMERIC_COLS = ["amount", "time_sec", "age", *PCA_COLS]
CATEGORICAL_COLS = ["domain", "cat_1", "cat_2"]
ALL_FEATURES = [*CATEGORICAL_COLS, *NUMERIC_COLS]

DATASET_PATHS = {
    "credit_card": DATA_DIR / "credit_card" / "creditcard.csv",
    "ecommerce": DATA_DIR / "ecommerce" / "Fraud_Data.csv",
    "insurance": DATA_DIR / "insurance" / "fraud_oracle.csv",
}

TEXT_DATASET_PATHS = {
    "sms": DATA_DIR / "messages" / "spam.csv",
    "email": DATA_DIR / "messages" / "Phishing_Email.csv",
}
