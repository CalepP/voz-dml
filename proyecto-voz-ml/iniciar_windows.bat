@echo off
chcp 65001 >nul
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1

echo ========================================================
echo   VozML ES - Plataforma Local de Comandos de Voz (3 ML)
echo ========================================================

:: Verificar si se esta ejecutando desde un CD/DVD de solo lectura
echo test > .permiso_tmp 2>nul
if errorlevel 1 (
    echo [AVISO] Esta carpeta es de solo lectura ^(posiblemente un CD/DVD^).
    echo Por favor, copie primero la carpeta "proyecto-voz-ml" a su Escritorio
    echo o Documentos y vuelva a ejecutar iniciar_windows.bat desde ahi.
    pause
    exit /b 1
)
del .permiso_tmp >nul 2>&1

if not exist venv (
    echo [1/3] Creando entorno virtual Python...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] No se encontro Python. Instale Python 3.10 o superior desde python.org.
        pause
        exit /b 1
    )
)

call venv\Scripts\activate
echo [2/3] Verificando dependencias...
pip install -r requirements.txt

if not exist backend\modelos_guardados\metricas_cnn.json (
    echo [2.5/3] Entrenando modelos iniciales...
    python backend\entrenar_todo.py
) else (
    echo [2.5/3] Modelos preentrenados detectados y listos.
)

echo [3/3] Iniciando servidor local 100%% offline en http://127.0.0.1:8000 ...
start http://127.0.0.1:8000
uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
