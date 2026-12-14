"""Create a project-local environment and open the CPU app once ready."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
EXE = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
URL = "http://127.0.0.1:8751"


def ready():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=1) as r:
            return b"ONNX CPU + NumPy" in r.read()
    except OSError:
        return False


def open_page():
    for _ in range(100):
        if ready():
            webbrowser.open(URL)
            return
        time.sleep(0.5)


def main():
    os.chdir(ROOT)
    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        raise SystemExit("Please use 64-bit Python 3.12.")
    if not EXE.exists():
        print("Creating a Python environment in this folder...", flush=True)
        venv.create(ENV, with_pip=True)
    stamp = ENV / "prism.version"
    version = hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()
    if not stamp.exists() or stamp.read_text() != version:
        subprocess.check_call(
            [str(EXE), "-m", "pip", "install", "-r", "requirements.txt"]
        )
        subprocess.check_call([str(EXE), "-m", "pip", "check"])
        stamp.write_text(version)
    subprocess.check_call([str(EXE), "-m", "prism.download"])
    if "--install-only" in sys.argv:
        return
    if ready():
        webbrowser.open(URL)
        return
    print("Opening " + URL + "  |  Press Ctrl+C to stop.", flush=True)
    if not os.environ.get("PRISM_NO_BROWSER"):
        threading.Thread(target=open_page, daemon=True).start()
    try:
        raise SystemExit(
            subprocess.call(
                [
                    str(EXE),
                    "-m",
                    "uvicorn",
                    "prism.api:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8751",
                    "--no-access-log",
                ]
            )
        )
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
