import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

from backend.preprocesamiento import (
    obtener_comandos,
    cargar_audio_archivo,
    detectar_silencio,
    preprocesar_senal,
    extraer_espectrograma_mel,
    extraer_vector_mfcc,
)
from backend.modelo_cnn import entrenar_modelo_profundo
from backend.modelo_cluster import entrenar_modelos_clustering
from backend.modelo_rl import AgenteQLearning

DIR_DATASET = os.path.join(RAIZ, "backend", "dataset")
DIR_MODELOS = os.path.join(RAIZ, "backend", "modelos_guardados")


def desplazar_sin_wrap(y: np.ndarray, shift: int) -> np.ndarray:
    """Desplaza el audio rellenando con ceros sin envolver el final al principio."""
    out = np.zeros_like(y)
    if shift > 0:
        out[shift:] = y[:-shift]
    elif shift < 0:
        out[:shift] = y[-shift:]
    else:
        out[:] = y
    return out


def cambiar_velocidad(y: np.ndarray, factor: float) -> np.ndarray:
    """Altera ligeramente la velocidad/tono del audio manteniendo longitud N_SAMPLES."""
    indices = np.arange(0, len(y), factor)
    indices = indices[indices < len(y)]
    estirado = np.interp(indices, np.arange(len(y)), y).astype(np.float32)
    if len(estirado) < len(y):
        return np.pad(estirado, (0, len(y) - len(estirado)))
    return estirado[:len(y)]


def aumentar_audio(y: np.ndarray, rng: np.random.Generator) -> list:
    """Genera 10 muestras por cada audio real (original + 9 variaciones realistas)."""
    variaciones = [y]
    for shift in (-2400, -1200, 1200, 2400):
        variaciones.append(desplazar_sin_wrap(y, shift))
    for factor in (0.92, 1.08):
        variaciones.append(cambiar_velocidad(y, factor))
    for nivel in (0.006, 0.015):
        variaciones.append(np.clip(y + rng.normal(0, nivel, len(y)).astype(np.float32), -1.0, 1.0))
    variaciones.append(np.clip(y * 0.78, -1.0, 1.0))
    return variaciones


def cargar_dataset():
    comandos_disponibles = obtener_comandos(DIR_DATASET)
    X_spec, X_mfcc, y, grupos = [], [], [], []
    clases_activas = []
    clases_omitidas = []
    descartados_silencio = 0
    rng = np.random.default_rng(42)
    id_audio = 0

    for cmd in comandos_disponibles:
        carpeta = os.path.join(DIR_DATASET, cmd)
        os.makedirs(carpeta, exist_ok=True)
        archivos = sorted(f for f in os.listdir(carpeta) if f.lower().endswith(".wav"))
        validos_cmd = []

        for arch in archivos:
            ruta = os.path.join(carpeta, arch)
            try:
                audio = cargar_audio_archivo(ruta)
                es_silencio, rms, _ = detectar_silencio(audio, umbral_rms=0.005, umbral_pico=0.02)
                if es_silencio:
                    descartados_silencio += 1
                    print(f"[AVISO] Audio casi silencioso omitido ({cmd}/{arch}, rms={rms:.4f})")
                    continue
                validos_cmd.append(preprocesar_senal(audio))
            except Exception as e:
                print(f"[AVISO] Error al procesar {ruta}: {e}")

        if len(validos_cmd) < 2:
            clases_omitidas.append((cmd, len(validos_cmd)))
            continue

        idx_clase = len(clases_activas)
        clases_activas.append(cmd)
        for audio_prep in validos_cmd:
            for var in aumentar_audio(audio_prep, rng):
                X_spec.append(extraer_espectrograma_mel(var))
                X_mfcc.append(extraer_vector_mfcc(var))
                y.append(idx_clase)
                grupos.append(id_audio)
            id_audio += 1

    return (
        np.array(X_spec),
        np.array(X_mfcc),
        np.array(y),
        np.array(grupos),
        clases_activas,
        clases_omitidas,
        descartados_silencio,
    )


def ejecutar_pipeline_completo():
    print("[1/3] Preprocesando dataset real con Data Augmentation x10...")
    X_spec, X_mfcc, y, grupos, clases_activas, clases_omitidas, descartados = cargar_dataset()

    if len(clases_activas) < 2:
        raise RuntimeError(
            "Se necesitan al menos 2 comandos con >=2 grabaciones reales válidas para entrenar."
        )
    if clases_omitidas:
        resumen_om = ", ".join(f"{c} ({n})" for c, n in clases_omitidas)
        print(f"      [AVISO] Comandos omitidos por tener <2 muestras válidas: {resumen_om}")

    print(
        f"      Comandos activos: {len(clases_activas)} | Audios reales válidos: {len(set(grupos))} "
        f"| Omitidos por silencio: {descartados} | Muestras totales (x10): {len(y)}"
    )

    print("[2/3] Entrenando Modelo Profundo (CRNN / Ensamble MLP+SVM · 228 rasgos)...")
    metricas_cnn = entrenar_modelo_profundo(X_spec, y, clases_activas, DIR_MODELOS, grupos=grupos)
    print(
        f"      Validación honesta (grabaciones no vistas): "
        f"Accuracy={metricas_cnn['accuracy_validacion']*100:.2f}% | "
        f"Macro F1={metricas_cnn['f1_macro']*100:.2f}%"
    )

    print("[3/4] Entrenando Clustering No Supervisado (k-Means + DBSCAN + PCA)...")
    resumen_cluster = entrenar_modelos_clustering(X_mfcc, y, clases_activas, DIR_MODELOS)
    print(
        f"      Silhouette Score: {resumen_cluster['silhouette_score']} | "
        f"Outliers DBSCAN: {resumen_cluster['dbscan_outliers_detectados']}"
    )

    print("[4/4] Entrenando Agente de Aprendizaje por Refuerzo (Q-Learning · 400 episodios)...")
    agente_rl = AgenteQLearning(DIR_MODELOS)
    resumen_rl = agente_rl.entrenar_episodios(n_episodios=400, reiniciar=True)
    print(f"      Política óptima aprendida: {resumen_rl['politica_optima']}")
    return metricas_cnn, resumen_cluster, resumen_rl


if __name__ == "__main__":
    ejecutar_pipeline_completo()
