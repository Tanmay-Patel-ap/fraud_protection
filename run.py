import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
VENV_DIR = ROOT_DIR / ".venv"
DATA_DIR = ROOT_DIR / "data"
REQUIREMENTS_FILE = ROOT_DIR / "requirements.txt"

DOMAIN_FILES: dict[str, tuple[str, ...]] = {
    "credit_card": ("creditcard.csv",),
    "ecommerce": ("Fraud_Data.csv", "IpAddress_to_Country.csv"),
    "insurance": ("fraud_oracle.csv",),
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
        [str(python_path), "-c", "import pandas, numpy, sklearn, matplotlib, seaborn"],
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


def available_domains() -> list[str]:
    return [domain for domain, files in DOMAIN_FILES.items() if (DATA_DIR / domain / files[0]).exists()]


def main() -> None:
    python_path = ensure_venv()
    ensure_dependencies(python_path)
    organize_data()
    domains = available_domains()
    if not domains:
        print("No datasets found in data/. Expected one of:")
        for domain, files in DOMAIN_FILES.items():
            print(f"  data/{domain}/{files[0]}")
        return
    for domain in domains:
        print(f"\n=== EDA: {domain} ===")
        subprocess.run([str(python_path), "-m", "src.eda", "--domain", domain], cwd=str(ROOT_DIR), check=True)
    print("\nDone. Plots saved under reports/<domain>/.")


if __name__ == "__main__":
    try:
        main()
    finally:
        if "--no-pause" not in sys.argv and sys.stdin and sys.stdin.isatty():
            input("\nPress Enter to exit...")
