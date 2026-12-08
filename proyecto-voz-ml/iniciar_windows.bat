@echo off
echo ============================================
echo   VozML - Instalacion y Ejecucion Rapida
echo ============================================
if not exist venv (
    echo Creando entorno virtual...
    python -m venv venv
)
call venv\Scripts\activate
echo Instalando dependencias...
pip install -r requirements.txt
echo Entrenando modelos iniciales (si es necesario)...
python backend\entrenar_todo.py
echo Iniciando servidor en http://127.0.0.1:8000 ...
start http://127.0.0.1:8000
uvicorn backend.main:app --reload
pause
