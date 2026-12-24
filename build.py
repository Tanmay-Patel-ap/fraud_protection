import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
VENV_DIR = ROOT_DIR / ".venv"
DATA_DIR = ROOT_DIR / "data"
MODEL_PATH = ROOT_DIR / "models" / "fraud_model.joblib"
TEXT_MODEL_PATH = ROOT_DIR / "models" / "text_fraud_model.joblib"
REQUIREMENTS_FILE = ROOT_DIR / "requirements.txt"

DOMAIN_FILES: dict[str, tuple[str, ...]] = {
    "credit_card": ("creditcard.csv",),
    "ecommerce": ("Fraud_Data.csv", "IpAddress_to_Country.csv"),
    "insurance": ("fraud_oracle.csv",),
    "messages": ("spam.csv", "Phishing_Email.csv"),
}


def venv_python() -> Path:
    return VENV_DIR / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def ensure_venv() -> Path:
    python_path = venv_python()
    if not python_path.exists():
        print("Creating .venv...")
        subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)
    return python_path


def ensure_dependencies(python_path: Path) -> None:
    check = subprocess.run(
        [str(python_path), "-c", "import pandas, numpy, sklearn, fastapi, uvicorn, pydantic, pytest, httpx"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode == 0:
        return
    print("Installing dependencies...")
    subprocess.run([str(python_path), "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)], check=True)


def organize_data() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for domain, filenames in DOMAIN_FILES.items():
        for filename in filenames:
            src = DATA_DIR / filename
            dest = DATA_DIR / domain / filename
            if src.exists() and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dest))
                print(f"Moved {filename} -> data/{domain}/{filename}")


def has_any(domains: tuple[str, ...]) -> bool:
    return any((DATA_DIR / d / f).exists() for d in domains for f in DOMAIN_FILES[d])


def main() -> None:
    python_path = ensure_venv()
    ensure_dependencies(python_path)
    organize_data()

    if not MODEL_PATH.exists() and has_any(("credit_card", "ecommerce", "insurance")):
        print("\nTraining tabular fraud model...")
        subprocess.run([str(python_path), "-m", "src.train"], cwd=str(ROOT_DIR), check=True)
    if not TEXT_MODEL_PATH.exists() and has_any(("messages",)):
        print("\nTraining text scam model...")
        subprocess.run([str(python_path), "-m", "src.text_train"], cwd=str(ROOT_DIR), check=True)

    if "--skip-tests" not in sys.argv:
        print("\nRunning checks...")
        subprocess.run([str(python_path), "-m", "pytest", "-q"], cwd=str(ROOT_DIR), check=True)

    if not MODEL_PATH.exists() and not TEXT_MODEL_PATH.exists():
        print("\nNo datasets found in data/. Add CSV files (see README.md) and rerun build.py.")
        return
    print("\nBuild complete. Run 'python run.py' to start the app.")


if __name__ == "__main__":
    main()
