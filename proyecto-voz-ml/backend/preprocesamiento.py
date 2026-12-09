import io
import os
import re
import unicodedata
import base64
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

SAMPLE_RATE = 16000
DURACION_SEG = 1.5
N_SAMPLES = int(SAMPLE_RATE * DURACION_SEG)
N_MELS = 64
N_MFCC = 20
FMIN_VOZ = 130
FMAX_VOZ = 7600

COMANDOS_BASE = [
    "encender", "apagar", "arriba", "abajo", "si", "no",
    "izquierda", "derecha", "abrir", "cerrar", "pausa",
    "detener", "siguiente", "anterior", "ayuda", "musica"
]

# Mantenido por compatibilidad con módulos existentes
COMANDOS = list(COMANDOS_BASE)


def normalizar_nombre_comando(nombre: str) -> str:
    """Normaliza un nombre de comando a minúsculas ASCII seguras para carpeta."""
    texto = unicodedata.normalize("NFKD", nombre.strip().lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[^a-z0-9_]+", "_", texto).strip("_")
    return texto


def obtener_comandos(dir_dataset: str = None) -> list:
    """
    Devuelve los 16 comandos base más cualquier comando adicional creado en dir_dataset.
    Mantiene un orden determinista.
    """
    lista = list(COMANDOS_BASE)
    if dir_dataset and os.path.isdir(dir_dataset):
        extras = sorted(
            d for d in os.listdir(dir_dataset)
            if os.path.isdir(os.path.join(dir_dataset, d)) and not d.startswith(".")
        )
        for d in extras:
            if d not in lista:
                lista.append(d)
    return lista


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


def detectar_silencio(
    y: np.ndarray,
    umbral_rms: float = 0.008,
    umbral_pico: float = 0.025
) -> tuple:
    """
    Evalúa si el audio crudo (antes de normalizar) corresponde a silencio o señal muy débil.
    Retorna (es_silencio, rms, pico).
    """
    if y is None or len(y) == 0:
        return True, 0.0, 0.0
    y_sin_dc = y - float(np.mean(y))
    rms = float(np.sqrt(np.mean(y_sin_dc ** 2)))
    pico = float(np.max(np.abs(y_sin_dc)))
    es_silencio = (rms < umbral_rms) or (pico < umbral_pico)
    return es_silencio, round(rms, 5), round(pico, 5)


def _filtrar_y_limpiar_ruido(y: np.ndarray) -> np.ndarray:
    """
    Elimina sesgo de micrófono/sesión:
    1. Filtro pasa-altos Butterworth (130 Hz) para remover zumbido eléctrico y ruido grave.
    2. Sustracción espectral suave para atenuar ruido estacionario de fondo.
    """
    # 1. Filtro pasa-altos a 130 Hz
    nyq = 0.5 * SAMPLE_RATE
    b, a = butter(4, FMIN_VOZ / nyq, btype="high")
    if len(y) > 30:
        y = filtfilt(b, a, y).astype(np.float32)

    # 2. Sustracción espectral suave (elimina piso de ruido constante entre sesiones)
    stft = librosa.stft(y, n_fft=512, hop_length=128)
    mag = np.abs(stft)
    fase = np.angle(stft)
    perfil_ruido = np.percentile(mag, 15, axis=1, keepdims=True)
    mag_limpia = np.maximum(mag - 1.35 * perfil_ruido, 0.04 * mag)
    y_limpia = librosa.istft(mag_limpia * np.exp(1j * fase), hop_length=128, length=len(y))
    return y_limpia.astype(np.float32)


def preprocesar_senal(y: np.ndarray) -> np.ndarray:
    """
    Etapa de preprocesamiento robusta entre distintos micrófonos y salas:
    1. Eliminación de desplazamiento DC.
    2. Filtro pasa-altos (130 Hz) + reducción espectral de ruido de fondo.
    3. Recorte de silencios al inicio y al final (trim).
    4. Normalización de amplitud [-1, 1].
    5. Ajuste a longitud fija (padding o recorte a 1.5 segundos / 24,000 muestras).
    """
    if y is None or len(y) == 0:
        return np.zeros(N_SAMPLES, dtype=np.float32)

    # 1. Eliminar DC offset
    y = (y - float(np.mean(y))).astype(np.float32)

    # 2. Filtro pasa-altos y limpieza espectral de ruido estacionario
    y = _filtrar_y_limpiar_ruido(y)

    # 3. Recorte de silencios (ahora preciso porque el zumbido ya fue removido)
    y_trim, _ = librosa.effects.trim(y, top_db=22)
    if len(y_trim) < int(0.12 * SAMPLE_RATE):
        y_trim = y

    # 4. Normalización de amplitud pico
    pico = float(np.max(np.abs(y_trim)))
    if pico > 1e-6:
        y_norm = y_trim / pico
    else:
        y_norm = y_trim

    # 5. Longitud fija (24,000 muestras = 1.5 s a 16 kHz)
    if len(y_norm) < N_SAMPLES:
        pad_total = N_SAMPLES - len(y_norm)
        pad_izq = pad_total // 2
        pad_der = pad_total - pad_izq
        y_fijo = np.pad(y_norm, (pad_izq, pad_der), mode="constant")
    else:
        y_fijo = y_norm[:N_SAMPLES]

    return y_fijo.astype(np.float32)


def extraer_espectrograma_mel(y: np.ndarray) -> np.ndarray:
    """Genera el Espectrograma Mel (130 Hz - 7600 Hz) normalizado [0, 1] para la CRNN/Ensamble."""
    S = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=512, hop_length=256,
        fmin=FMIN_VOZ, fmax=FMAX_VOZ,
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    s_min, s_max = S_db.min(), S_db.max()
    if s_max - s_min > 1e-6:
        S_norm = (S_db - s_min) / (s_max - s_min)
    else:
        S_norm = np.zeros_like(S_db)
    return S_norm.astype(np.float32)


def extraer_vector_mfcc(y: np.ndarray) -> np.ndarray:
    """
    Extrae un vector compacto de características acústicas (media y desviación de MFCC +
    centroide espectral, tasa de cruces por cero y RMS) para Clustering (k-Means / DBSCAN).
    """
    mfcc = librosa.feature.mfcc(
        y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC, fmin=FMIN_VOZ, fmax=FMAX_VOZ
    )
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE)) / (SAMPLE_RATE / 2.0)
    rms = np.mean(librosa.feature.rms(y=y))

    return np.concatenate([mfcc_mean, mfcc_std, [zcr, centroid, rms]]).astype(np.float32)


def generar_imagen_espectrograma_base64(y: np.ndarray) -> str:
    """Renderiza el Espectrograma Mel como imagen PNG en base64 para mostrarlo en la web."""
    S = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=512, hop_length=256,
        fmin=FMIN_VOZ, fmax=FMAX_VOZ,
    )
    S_db = librosa.power_to_db(S, ref=np.max)

    fig, ax = plt.subplots(figsize=(6, 2.4), dpi=110)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    img = librosa.display.specshow(
        S_db, sr=SAMPLE_RATE, hop_length=256, x_axis="time", y_axis="mel", ax=ax, cmap="magma"
    )
    ax.set_title("Espectrograma Mel (Entrada a la CRNN / Ensamble)", color="#e2e8f0", fontsize=10, pad=6)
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
