import io
import base64
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile

SAMPLE_RATE = 16000
DURACION_SEG = 1.5
N_SAMPLES = int(SAMPLE_RATE * DURACION_SEG)
N_MELS = 64
N_MFCC = 20

COMANDOS = [
    "encender", "apagar", "arriba", "abajo", "si", "no",
    "izquierda", "derecha", "abrir", "cerrar", "pausa",
    "detener", "siguiente", "anterior", "ayuda", "musica"
]


def cargar_audio_bytes(audio_bytes: bytes, sr_objetivo: int = SAMPLE_RATE) -> np.ndarray:
    """Carga un archivo WAV desde bytes, lo convierte a mono y lo remuestrea."""
    try:
        sr_orig, data = wavfile.read(io.BytesIO(audio_bytes))
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if np.issubdtype(data.dtype, np.integer):
            max_val = np.iinfo(data.dtype).max
            data = data.astype(np.float32) / float(max_val)
        else:
            data = data.astype(np.float32)

        if sr_orig != sr_objetivo:
            data = librosa.resample(data, orig_sr=sr_orig, target_sr=sr_objetivo)
        return data
    except Exception:
        # Respaldo con librosa si el encabezado WAV varía
        y, _ = librosa.load(io.BytesIO(audio_bytes), sr=sr_objetivo, mono=True)
        return y.astype(np.float32)


def cargar_audio_archivo(ruta: str, sr_objetivo: int = SAMPLE_RATE) -> np.ndarray:
    """Carga un archivo WAV desde disco."""
    with open(ruta, "rb") as f:
        return cargar_audio_bytes(f.read(), sr_objetivo=sr_objetivo)


def preprocesar_senal(y: np.ndarray) -> np.ndarray:
    """
    Etapa de preprocesamiento:
    1. Recorte de silencios al inicio y al final (trim).
    2. Normalización de amplitud [-1, 1].
    3. Ajuste a longitud fija (padding o recorte a 1.5 segundos).
    """
    if y is None or len(y) == 0:
        return np.zeros(N_SAMPLES, dtype=np.float32)

    # 1. Recorte de silencios
    y_trim, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trim) < int(0.1 * SAMPLE_RATE):
        y_trim = y

    # 2. Normalización
    pico = np.max(np.abs(y_trim))
    if pico > 1e-6:
        y_norm = y_trim / pico
    else:
        y_norm = y_trim

    # 3. Longitud fija
    if len(y_norm) < N_SAMPLES:
        pad_total = N_SAMPLES - len(y_norm)
        pad_izq = pad_total // 2
        pad_der = pad_total - pad_izq
        y_fijo = np.pad(y_norm, (pad_izq, pad_der), mode="constant")
    else:
        y_fijo = y_norm[:N_SAMPLES]

    return y_fijo.astype(np.float32)


def extraer_espectrograma_mel(y: np.ndarray) -> np.ndarray:
    """Genera el Espectrograma Mel en decibelios normalizado [0, 1] para la CNN."""
    S = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=512, hop_length=256
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    # Normalizar a [0, 1]
    s_min, s_max = S_db.min(), S_db.max()
    if s_max - s_min > 1e-6:
        S_norm = (S_db - s_min) / (s_max - s_min)
    else:
        S_norm = np.zeros_like(S_db)
    return S_norm.astype(np.float32)


def extraer_vector_mfcc(y: np.ndarray) -> np.ndarray:
    """
    Extrae un vector compacto de características acústicas (media y desviación de MFCC +
    centroide espectral y tasa de cruces por cero) para Clustering (k-Means / DBSCAN).
    """
    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE)) / (SAMPLE_RATE / 2.0)
    rms = np.mean(librosa.feature.rms(y=y))

    return np.concatenate([mfcc_mean, mfcc_std, [zcr, centroid, rms]]).astype(np.float32)


def generar_imagen_espectrograma_base64(y: np.ndarray) -> str:
    """Renderiza el Espectrograma Mel como imagen PNG en base64 para mostrarlo en la web."""
    S = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=512, hop_length=256
    )
    S_db = librosa.power_to_db(S, ref=np.max)

    fig, ax = plt.subplots(figsize=(6, 2.4), dpi=110)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    img = librosa.display.specshow(
        S_db, sr=SAMPLE_RATE, hop_length=256, x_axis="time", y_axis="mel", ax=ax, cmap="magma"
    )
    ax.set_title("Espectrograma Mel (Entrada a la CNN)", color="#e2e8f0", fontsize=10, pad=6)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.xaxis.label.set_color("#94a3b8")
    ax.yaxis.label.set_color("#94a3b8")
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelsize=7)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#94a3b8")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
