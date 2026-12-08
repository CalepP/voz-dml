import os
import time
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.preprocesamiento import (
    COMANDOS,
    cargar_audio_bytes,
    preprocesar_senal,
    extraer_espectrograma_mel,
    extraer_vector_mfcc,
    generar_imagen_espectrograma_base64,
)
from backend.modelo_cnn import PredictorProfundo
from backend.modelo_cluster import AnalizadorClustering
from backend.entrenar_todo import DIR_DATASET, DIR_MODELOS, ejecutar_pipeline_completo

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_FRONTEND = os.path.join(RAIZ, "frontend")

app = FastAPI(title="Reconocimiento de Comandos de Voz - ML")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Si aún no existen modelos guardados, entrenar automáticamente al iniciar
if not os.path.exists(os.path.join(DIR_MODELOS, "metricas_cnn.json")):
    ejecutar_pipeline_completo()

predictor_cnn = PredictorProfundo(DIR_MODELOS)
analizador_cluster = AnalizadorClustering(DIR_MODELOS)


@app.get("/")
def servir_inicio():
    return FileResponse(os.path.join(DIR_FRONTEND, "index.html"))


app.mount("/static", StaticFiles(directory=DIR_FRONTEND), name="static")


@app.get("/api/estado")
def obtener_estado():
    conteo_dataset = {}
    for cmd in COMANDOS:
        carpeta = os.path.join(DIR_DATASET, cmd)
        os.makedirs(carpeta, exist_ok=True)
        conteo_dataset[cmd] = len([f for f in os.listdir(carpeta) if f.endswith(".wav")])

    return {
        "comandos": COMANDOS,
        "metricas_cnn": predictor_cnn.metricas,
        "mapa_clusters": analizador_cluster.mapa,
        "conteo_dataset": conteo_dataset
    }


@app.post("/api/predecir")
async def predecir_audio(archivo: UploadFile = File(...)):
    contenido = await archivo.read()
    if not contenido:
        raise HTTPException(status_code=400, detail="El archivo de audio está vacío.")

    try:
        audio = cargar_audio_bytes(contenido)
        audio_prep = preprocesar_senal(audio)

        espectrograma = extraer_espectrograma_mel(audio_prep)
        vector_mfcc = extraer_vector_mfcc(audio_prep)

        res_cnn = predictor_cnn.predecir(espectrograma)
        res_cluster = analizador_cluster.proyectar_nuevo_audio(vector_mfcc)
        img_spec = generar_imagen_espectrograma_base64(audio_prep)

        return {
            "cnn": res_cnn,
            "clustering": res_cluster,
            "espectrograma_b64": img_spec
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al procesar audio: {str(e)}")


@app.post("/api/dataset/guardar")
async def guardar_muestra_dataset(
    comando: str = Form(...),
    archivo: UploadFile = File(...)
):
    if comando not in COMANDOS:
        raise HTTPException(status_code=400, detail=f"Comando inválido. Opciones: {COMANDOS}")

    contenido = await archivo.read()
    carpeta = os.path.join(DIR_DATASET, comando)
    os.makedirs(carpeta, exist_ok=True)

    nombre = f"voz_{comando}_{int(time.time()*1000)}.wav"
    ruta = os.path.join(carpeta, nombre)
    with open(ruta, "wb") as f:
        f.write(contenido)

    total = len([f for f in os.listdir(carpeta) if f.endswith(".wav")])
    return {"mensaje": f"Muestra guardada en '{comando}'", "archivo": nombre, "total_clase": total}


@app.post("/api/reentrenar")
def reentrenar_modelos():
    try:
        metricas, mapa = ejecutar_pipeline_completo()
        predictor_cnn.cargar()
        analizador_cluster.cargar()
        return {
            "mensaje": "Modelos reentrenados exitosamente",
            "metricas_cnn": metricas,
            "mapa_clusters": mapa
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error durante el entrenamiento: {str(e)}")
