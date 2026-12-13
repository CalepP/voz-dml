"""Lanzador raíz de VozML ES: permite ejecutar `python ejecutar.py` desde la raíz del repositorio."""
import os
import subprocess
import sys

RAIZ = os.path.dirname(os.path.abspath(__file__))
PROYECTO = os.path.join(RAIZ, "proyecto-voz-ml")
SCRIPT = os.path.join(PROYECTO, "ejecutar.py")
VENV_PY = os.path.join(PROYECTO, "venv", "Scripts", "python.exe")
PYTHON = VENV_PY if os.path.exists(VENV_PY) else sys.executable

env = os.environ.copy()
env.setdefault("OPENBLAS_NUM_THREADS", "1")
env.setdefault("OMP_NUM_THREADS", "1")
env.setdefault("MKL_NUM_THREADS", "1")

raise SystemExit(subprocess.call([PYTHON, SCRIPT], cwd=PROYECTO, env=env))
