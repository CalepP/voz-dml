"""Lanzador directo para ejecutar VozML ES desde Visual Studio Code o terminal."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import threading
import time
import webbrowser

RAIZ = os.path.dirname(os.path.abspath(__file__))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

HOST = os.environ.get("VOZML_HOST", "127.0.0.1")
PORT = int(os.environ.get("VOZML_PORT", "8000"))
URL = f"http://{HOST}:{PORT}"


def abrir_navegador():
    time.sleep(1.8)
    try:
        webbrowser.open(URL)
    except Exception:
        pass


if __name__ == "__main__":
    import uvicorn

    print(f"Iniciando VozML ES en {URL} ...")
    if os.environ.get("VOZML_SIN_NAVEGADOR", "0") != "1":
        threading.Thread(target=abrir_navegador, daemon=True).start()
    uvicorn.run("backend.main:app", host=HOST, port=PORT, reload=False)
