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
    SAMPLE_RATE,
    obtener_comandos,
    cargar_audio_archivo,
    detectar_silencio,
    aislar_palabra_adaptativa,
    empaquetar_longitud_fija,
    extraer_espectrograma_mel,
    extraer_vector_mfcc,
)
from backend.modelo_cnn import extraer_rasgos_acusticos, entrenar_modelo_profundo
from backend.modelo_cluster import entrenar_modelos_clustering
from backend.modelo_rl import AgenteQLearning

DIR_DATASET = os.path.join(RAIZ, "backend", "dataset")
DIR_MODELOS = os.path.join(RAIZ, "backend", "modelos_guardados")


def cambiar_velocidad(y: np.ndarray, factor: float) -> np.ndarray:
    """Altera ligeramente la velocidad/tono de la palabra aislada."""
    indices = np.arange(0, len(y), factor)
    indices = indices[indices < len(y)]
    return np.interp(indices, np.arange(len(y)), y).astype(np.float32)


def aumentar_palabra(y_word: np.ndarray, dur_seg: float, rng: np.random.Generator) -> list:
    """
    Genera 12 variaciones realistas por cada audio real:
      - Original
      - 4 cambios de velocidad/ritmo (0.90, 0.95, 1.05, 1.11)
      - 3 niveles de ruido de sala/micrófono (inmuniza ante ruido en vivo)
      - 2 variaciones leves de recorte en bordes
      - 2 curvas de ecualización (micrófono grave vs brillante)
    """
    variaciones = [(y_word, dur_seg)]
    for factor in (0.90, 0.95, 1.05, 1.11):
        yw = cambiar_velocidad(y_word, factor)
        variaciones.append((yw, dur_seg / factor))
    for nivel in (0.015, 0.035, 0.06):
        ruido = rng.normal(0, nivel, len(y_word)).astype(np.float32)
        variaciones.append((np.clip(y_word + ruido, -1.0, 1.0), dur_seg))
    if len(y_word) > 600:
        variaciones.append((y_word[250:], max(0.1, dur_seg - 250.0 / SAMPLE_RATE)))
        variaciones.append((y_word[:-250], max(0.1, dur_seg - 250.0 / SAMPLE_RATE)))
    y_grave = np.convolve(y_word, [0.25, 0.5, 0.25], mode="same").astype(np.float32)
    y_brillo = np.clip(np.append(y_word[0], y_word[1:] - 0.35 * y_word[:-1]), -1.0, 1.0).astype(np.float32)
    variaciones.append((y_grave, dur_seg))
    variaciones.append((y_brillo, dur_seg))
    return variaciones


def cargar_dataset():
    comandos_disponibles = obtener_comandos(DIR_DATASET)
    X_spec, X_feat, X_mfcc, y, grupos = [], [], [], [], []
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
                validos_cmd.append(aislar_palabra_adaptativa(audio))
            except Exception as e:
                print(f"[AVISO] Error al procesar {ruta}: {e}")

        if len(validos_cmd) < 2:
            clases_omitidas.append((cmd, len(validos_cmd)))
            continue

        idx_clase = len(clases_activas)
        clases_activas.append(cmd)
        for y_word, dur_seg in validos_cmd:
            for yv, dv in aumentar_palabra(y_word, dur_seg, rng):
                y_fijo = empaquetar_longitud_fija(yv)
                X_spec.append(extraer_espectrograma_mel(y_fijo))
                X_feat.append(extraer_rasgos_acusticos(yv, dv))
                X_mfcc.append(extraer_vector_mfcc(y_fijo))
                y.append(idx_clase)
                grupos.append(id_audio)
            id_audio += 1

    return (
        np.array(X_spec),
        np.array(X_feat),
        np.array(X_mfcc),
        np.array(y),
        np.array(grupos),
        clases_activas,
        clases_omitidas,
        descartados_silencio,
    )


def ejecutar_pipeline_completo():
    print("[1/4] Preprocesando dataset real con VAD adaptativo y Data Augmentation x12...")
    X_spec, X_feat, X_mfcc, y, grupos, clases_activas, clases_omitidas, descartados = cargar_dataset()

    if len(clases_activas) < 2:
        raise RuntimeError(
            "Se necesitan al menos 2 comandos con >=2 grabaciones reales válidas para entrenar."
        )
    if clases_omitidas:
        resumen_om = ", ".join(f"{c} ({n})" for c, n in clases_omitidas)
        print(f"      [AVISO] Comandos omitidos por tener <2 muestras válidas: {resumen_om}")

    print(
        f"      Comandos activos: {len(clases_activas)} | Audios reales válidos: {len(set(grupos))} "
        f"| Omitidos por silencio: {descartados} | Muestras totales (x12): {len(y)}"
    )

    print("[2/4] Entrenando Modelo Profundo (MLP + SVM-RBF · 284 rasgos CMVN en 8 tramos)...")
    metricas_cnn = entrenar_modelo_profundo(
        X_spec, y, clases_activas, DIR_MODELOS, grupos=grupos, X_feat=X_feat
    )
    print(
        f"      Validación honesta OOF (grabaciones no vistas): "
        f"Accuracy={metricas_cnn['accuracy_validacion']*100:.2f}% | "
        f"Macro F1={metricas_cnn['f1_macro']*100:.2f}%"
    )

    print("[3/4] Entrenando Clustering No Supervisado (k-Means + DBSCAN + PCA + Ward)...")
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
