@echo off
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ============================================
echo   VozML ES - Instalacion y Ejecucion Local
echo ============================================
if not exist venv (
    echo Creando entorno virtual...
    python -m venv venv
)
call venv\Scripts\activate
echo Instalando dependencias...
pip install -r requirements.txt
echo Verificando / entrenando modelos...
python backend\entrenar_todo.py
echo Iniciando servidor offline en http://127.0.0.1:8000 ...
start http://127.0.0.1:8000
uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
