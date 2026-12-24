import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
VENV_DIR = ROOT_DIR / ".venv"
MODEL_PATH = ROOT_DIR / "models" / "fraud_model.joblib"
TEXT_MODEL_PATH = ROOT_DIR / "models" / "text_fraud_model.joblib"
URL = "http://127.0.0.1:8000"


def venv_python() -> Path:
    return VENV_DIR / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def wait_for_server(server: subprocess.Popen, timeout_sec: float = 25.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if server.poll() is not None:
            return False
        try:
            with opener.open(f"{URL}/health", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def main() -> None:
    python_path = venv_python()
    if not python_path.exists() or (not MODEL_PATH.exists() and not TEXT_MODEL_PATH.exists()):
        subprocess.run([sys.executable, str(ROOT_DIR / "build.py")], cwd=str(ROOT_DIR), check=True)
    if not MODEL_PATH.exists() and not TEXT_MODEL_PATH.exists():
        return

    print("Starting server...")
    server = subprocess.Popen(
        [str(python_path), "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT_DIR),
    )
    try:
        if not wait_for_server(server):
            print("Server failed to start (check if port 8000 is already in use).")
            if server.poll() is None:
                server.terminate()
                server.wait()
            sys.exit(1)
        print(f"Ready at {URL}")
        if "--no-browser" not in sys.argv and sys.stdin and sys.stdin.isatty():
            webbrowser.open(URL)
        server.wait()
    except KeyboardInterrupt:
        print("\nStopping server...")
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
