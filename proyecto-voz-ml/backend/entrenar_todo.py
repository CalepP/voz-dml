import os
import sys
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

from backend.preprocesamiento import (
    COMANDOS, SAMPLE_RATE, N_SAMPLES,
    cargar_audio_archivo, preprocesar_senal,
    extraer_espectrograma_mel, extraer_vector_mfcc,
)
from backend.modelo_cnn import entrenar_modelo_profundo
from backend.modelo_cluster import entrenar_modelos_clustering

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
    X_spec, X_mfcc, y, grupos = [], [], [], []
    rng = np.random.default_rng(42)
    id_audio = 0

    for idx, cmd in enumerate(COMANDOS):
        carpeta = os.path.join(DIR_DATASET, cmd)
        os.makedirs(carpeta, exist_ok=True)
        archivos = [f for f in os.listdir(carpeta) if f.endswith(".wav")]
        for arch in archivos:
            ruta = os.path.join(carpeta, arch)
            try:
                audio = cargar_audio_archivo(ruta)
                audio_prep = preprocesar_senal(audio)
                for var in aumentar_audio(audio_prep, rng):
                    X_spec.append(extraer_espectrograma_mel(var))
                    X_mfcc.append(extraer_vector_mfcc(var))
                    y.append(idx)
                    grupos.append(id_audio)
                id_audio += 1
            except Exception as e:
                print(f"[AVISO] Error al procesar {ruta}: {e}")

    return np.array(X_spec), np.array(X_mfcc), np.array(y), np.array(grupos)


def ejecutar_pipeline_completo():
    print(f"[1/3] Preprocesando dataset ({len(COMANDOS)} comandos) con Data Augmentation x10...")
    X_spec, X_mfcc, y, grupos = cargar_dataset()
    clases_presentes = len(set(y.tolist()))
    if clases_presentes < len(COMANDOS):
        faltantes = [COMANDOS[i] for i in range(len(COMANDOS)) if i not in set(y.tolist())]
        raise RuntimeError(f"Faltan grabaciones reales en: {', '.join(faltantes)}. Graba al menos 5 por comando.")
    print(f"      Audios reales: {len(set(grupos))} | Muestras totales (x10): {len(y)}")

    print("[2/3] Entrenando Modelo Profundo (CRNN / Ensamble MLP+SVM)...")
    metricas_cnn = entrenar_modelo_profundo(X_spec, y, COMANDOS, DIR_MODELOS, grupos=grupos)
    print(f"      Precisión validación honesta (audios no vistos): {metricas_cnn['accuracy_validacion']*100:.2f}%")

    print("[3/3] Entrenando Clustering (k-Means + DBSCAN)...")
    resumen_cluster = entrenar_modelos_clustering(X_mfcc, y, COMANDOS, DIR_MODELOS)
    print(f"      Silhouette Score: {resumen_cluster['silhouette_score']} | Outliers DBSCAN: {resumen_cluster['dbscan_outliers_detectados']}")
    return metricas_cnn, resumen_cluster


if __name__ == "__main__":
    ejecutar_pipeline_completo()
