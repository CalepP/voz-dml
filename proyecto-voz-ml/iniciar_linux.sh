#!/usr/bin/env bash
set -e
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "========================================================"
echo "  VozML ES - Plataforma Local de Comandos de Voz (3 ML)"
echo "========================================================"

if [ ! -w "." ]; then
  echo "[AVISO] Esta carpeta es de solo lectura (CD/DVD)."
  echo "Copie primero la carpeta proyecto-voz-ml a su equipo y ejecute ./iniciar_linux.sh"
  exit 1
fi

if [ ! -d "venv" ]; then
  echo "[1/3] Creando entorno virtual Python..."
  python3 -m venv venv
fi

source venv/bin/activate
echo "[2/3] Verificando dependencias..."
pip install -r requirements.txt

if [ ! -f "backend/modelos_guardados/metricas_cnn.json" ]; then
  echo "[2.5/3] Entrenando modelos iniciales..."
  python backend/entrenar_todo.py
else
  echo "[2.5/3] Modelos preentrenados detectados y listos."
fi

echo "[3/3] Iniciando servidor local en http://127.0.0.1:8000 ..."
uvicorn backend.main:app --host 127.0.0.1 --port 8000
