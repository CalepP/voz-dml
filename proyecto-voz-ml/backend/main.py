import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
import threading
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.preprocesamiento import (
    obtener_comandos,
    normalizar_nombre_comando,
    cargar_audio_bytes,
    detectar_silencio,
    aislar_palabra_adaptativa,
    empaquetar_longitud_fija,
    extraer_espectrograma_mel,
    extraer_vector_mfcc,
    generar_imagen_espectrograma_base64,
)
from backend.modelo_cnn import PredictorProfundo
from backend.modelo_cluster import AnalizadorClustering
from backend.modelo_rl import AgenteQLearning
from backend.entrenar_todo import DIR_DATASET, DIR_MODELOS, ejecutar_pipeline_completo

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_FRONTEND = os.path.join(RAIZ, "frontend")

app = FastAPI(title="VozML ES — Reconocimiento de Comandos de Voz (3 Paradigmas ML)")
_lock_entrenamiento = threading.Lock()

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
agente_rl = AgenteQLearning(DIR_MODELOS)


@app.get("/")
def servir_inicio():
    return FileResponse(os.path.join(DIR_FRONTEND, "index.html"))


app.mount("/static", StaticFiles(directory=DIR_FRONTEND), name="static")


@app.get("/api/estado")
def obtener_estado():
    comandos = obtener_comandos(DIR_DATASET)
    conteo_dataset = {}
    for cmd in comandos:
        carpeta = os.path.join(DIR_DATASET, cmd)
        os.makedirs(carpeta, exist_ok=True)
        conteo_dataset[cmd] = len([f for f in os.listdir(carpeta) if f.lower().endswith(".wav")])

    return {
        "comandos": comandos,
        "comandos_entrenados": predictor_cnn.clases,
        "metricas_cnn": predictor_cnn.metricas,
        "mapa_clusters": analizador_cluster.mapa,
        "rl": agente_rl.obtener_resumen(),
        "conteo_dataset": conteo_dataset,
    }


@app.post("/api/comandos/crear")
def crear_nuevo_comando(nombre: str = Form(...)):
    cmd = normalizar_nombre_comando(nombre)
    if not cmd or len(cmd) < 2 or len(cmd) > 24:
        raise HTTPException(
            status_code=400,
            detail="Nombre inválido. Usa entre 2 y 24 letras/números (ej. 'volumen', 'luz', 'menu').",
        )

    comandos_actuales = obtener_comandos(DIR_DATASET)
    if cmd in comandos_actuales:
        raise HTTPException(status_code=400, detail=f"El comando '{cmd}' ya existe.")

    carpeta = os.path.join(DIR_DATASET, cmd)
    os.makedirs(carpeta, exist_ok=True)

    return {
        "mensaje": f"Comando '{cmd}' creado. Graba al menos 5 muestras reales y presiona Reentrenar.",
        "comando": cmd,
        "comandos": obtener_comandos(DIR_DATASET),
    }


@app.post("/api/predecir")
async def predecir_audio(archivo: UploadFile = File(...)):
    t0 = time.perf_counter()
    contenido = await archivo.read()
    if not contenido:
        raise HTTPException(status_code=400, detail="El archivo de audio está vacío.")

    try:
        audio = cargar_audio_bytes(contenido)
        es_silencio, rms, pico = detectar_silencio(audio)
        y_word, dur_seg = aislar_palabra_adaptativa(audio)
        audio_prep = empaquetar_longitud_fija(y_word)
        img_spec = generar_imagen_espectrograma_base64(audio_prep)

        if es_silencio:
            res_rl = agente_rl.decidir_en_vivo(0.0, es_outlier=True, silencio_detectado=True)
            latencia_ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "silencio_detectado": True,
                "latencia_ms": latencia_ms,
                "energia": {"rms": rms, "pico": pico},
                "cnn": {
                    "comando": "SIN VOZ",
                    "confianza": 0.0,
                    "probabilidades": [],
                },
                "clustering": {
                    "x": 0.0,
                    "y": 0.0,
                    "cluster_kmeans": -1,
                    "distancia_centroide": 0.0,
                    "es_outlier_ruido": True,
                },
                "rl": res_rl,
                "espectrograma_b64": img_spec,
            }

        espectrograma = extraer_espectrograma_mel(audio_prep)
        vector_mfcc = extraer_vector_mfcc(audio_prep)

        res_cnn = predictor_cnn.predecir(espectrograma, y_word=y_word, dur_seg=dur_seg, audio_raw=audio)
        res_cluster = analizador_cluster.proyectar_nuevo_audio(vector_mfcc)
        res_rl = agente_rl.decidir_en_vivo(
            res_cnn["confianza"],
            es_outlier=res_cluster["es_outlier_ruido"],
            silencio_detectado=False,
        )
        latencia_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "silencio_detectado": False,
            "latencia_ms": latencia_ms,
            "energia": {"rms": rms, "pico": pico},
            "cnn": res_cnn,
            "clustering": res_cluster,
            "rl": res_rl,
            "espectrograma_b64": img_spec,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al procesar audio: {str(e)}")


@app.post("/api/rl/feedback")
def registrar_feedback_rl(
    estado: str = Form(...),
    accion: str = Form(...),
    fue_correcto: bool = Form(...),
    era_ruido: bool = Form(False),
    comando: str = Form(""),
):
    """Aplica la ecuación de Q-Learning en vivo a partir de la retroalimentación del usuario."""
    try:
        registro = agente_rl.registrar_retroalimentacion(
            estado=estado,
            accion=accion,
            fue_correcto=fue_correcto,
            era_ruido=era_ruido,
            comando_predicho=comando,
        )
        return {
            "mensaje": f"Tabla Q actualizada (recompensa {registro['recompensa']:+.0f})",
            "registro": registro,
            "rl": agente_rl.obtener_resumen(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error actualizando Q-Learning: {str(e)}")


@app.post("/api/rl/entrenar")
def entrenar_agente_rl(
    n_episodios: int = Form(400),
    alpha: float = Form(0.20),
    gamma: float = Form(0.90),
    epsilon: float = Form(0.15),
    temperatura: float = Form(1.5),
    estrategia: str = Form("epsilon_greedy"),
    reiniciar: bool = Form(True),
):
    """Entrena o re-simula episodios de Q-Learning con política ε-greedy o Softmax."""
    try:
        n_ep = max(50, min(2000, int(n_episodios)))
        resumen = agente_rl.entrenar_episodios(
            n_episodios=n_ep,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            temperatura=temperatura,
            estrategia=estrategia,
            reiniciar=reiniciar,
        )
        return {
            "mensaje": f"Agente Q-Learning entrenado ({n_ep} episodios, estrategia {resumen['estrategia']}).",
            "rl": resumen,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error entrenando agente RL: {str(e)}")


async def _guardar_muestra(comando: str, archivo: UploadFile):
    cmd = normalizar_nombre_comando(comando)
    comandos_validos = obtener_comandos(DIR_DATASET)
    if cmd not in comandos_validos:
        raise HTTPException(status_code=400, detail=f"Comando inválido. Opciones: {comandos_validos}")

    contenido = await archivo.read()
    if not contenido:
        raise HTTPException(status_code=400, detail="El archivo de audio está vacío.")

    try:
        audio = cargar_audio_bytes(contenido)
        es_silencio, rms, _ = detectar_silencio(audio, umbral_rms=0.005, umbral_pico=0.02)
        if es_silencio:
            raise HTTPException(
                status_code=400,
                detail=f"Audio demasiado silencioso (rms={rms:.4f}). Acércate al micrófono y vuelve a grabar.",
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"El archivo no es un audio WAV válido: {str(e)}")

    carpeta = os.path.join(DIR_DATASET, cmd)
    os.makedirs(carpeta, exist_ok=True)

    nombre = f"voz_{cmd}_{int(time.time() * 1000)}.wav"
    ruta = os.path.join(carpeta, nombre)
    with open(ruta, "wb") as f:
        f.write(contenido)

    total = len([f for f in os.listdir(carpeta) if f.lower().endswith(".wav")])
    return {"mensaje": f"Muestra guardada en '{cmd}'", "archivo": nombre, "total_clase": total}


@app.post("/api/dataset/guardar")
async def guardar_muestra_dataset(
    comando: str = Form(...),
    archivo: UploadFile = File(...),
):
    return await _guardar_muestra(comando, archivo)


@app.post("/api/grabar-muestra")
async def grabar_muestra_alias(
    comando: str = Form(...),
    archivo: UploadFile = File(...),
):
    """Alias documentado en el Informe Final para guardar muestras reales."""
    return await _guardar_muestra(comando, archivo)


@app.post("/api/reentrenar")
def reentrenar_modelos():
    if not _lock_entrenamiento.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Ya hay un reentrenamiento en curso. Espera unos segundos.")
    try:
        metricas, mapa, rl_resumen = ejecutar_pipeline_completo()
        predictor_cnn.cargar()
        analizador_cluster.cargar()
        agente_rl.cargar()
        return {
            "mensaje": "Los 3 modelos (Supervisado, No Supervisado y RL) fueron reentrenados exitosamente.",
            "metricas_cnn": metricas,
            "mapa_clusters": mapa,
            "rl": rl_resumen,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error durante el entrenamiento: {str(e)}")
    finally:
        _lock_entrenamiento.release()
