from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.2


@dataclass(frozen=True)
class DomainConfig:
    name: str
    data_path: Path
    target_col: str
    positive_label: int | str = 1
    ignore_labels: tuple[str, ...] = ()
    drop_cols: tuple[str, ...] = ()
    numeric_scale_cols: tuple[str, ...] = ()
    numeric_passthrough_cols: tuple[str, ...] = ()
    categorical_cols: tuple[str, ...] = ()
    time_col: str | None = None
    group_col: str | None = None
    sample_rows: int | None = None


DOMAIN_CONFIGS: dict[str, DomainConfig] = {
    "credit_card": DomainConfig(
        name="credit_card",
        data_path=DATA_DIR / "credit_card" / "creditcard.csv",
        target_col="Class",
        numeric_scale_cols=("Time", "Amount"),
        numeric_passthrough_cols=tuple(f"V{i}" for i in range(1, 29)),
    ),
    "ecommerce": DomainConfig(
        name="ecommerce",
        data_path=DATA_DIR / "ecommerce" / "Fraud_Data.csv",
        target_col="class",
        drop_cols=("user_id", "signup_time", "device_id", "ip_address"),
        numeric_scale_cols=("purchase_value", "age"),
        categorical_cols=("source", "browser", "sex"),
        time_col="purchase_time",
    ),
    "insurance": DomainConfig(
        name="insurance",
        data_path=DATA_DIR / "insurance" / "fraud_oracle.csv",
        target_col="FraudFound_P",
        drop_cols=("PolicyNumber", "RepNumber"),
    ),
}
