"""Start Partition Forge:  python backend/run.py  then open http://127.0.0.1:8765"""
import os, sys, threading, webbrowser
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8765))
    if "--no-browser" not in sys.argv:
        threading.Timer(4, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    uvicorn.run("p2s.main:app", host="127.0.0.1", port=port, log_level="warning")
