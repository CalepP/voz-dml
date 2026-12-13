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
FMIN_VOZ = 150
FMAX_VOZ = 7400
TOP_DB_VOZ = 42.0

COMANDOS_BASE = [
    "encender", "apagar", "arriba", "abajo", "si", "no",
    "izquierda", "derecha", "abrir", "cerrar", "pausa",
    "detener", "siguiente", "anterior", "ayuda", "musica",
    "volumen", "silencio", "menu", "aceptar", "cancelar",
    "buscar", "guardar", "salir", "repetir", "llamada",
    "alarma", "camara", "tiempo", "luz"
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
    Devuelve los 30 comandos base más cualquier comando adicional creado en dir_dataset.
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
    Elimina sesgo de micrófono/sesión y ruido de sala:
    1. Filtro pasa-banda Butterworth (150 Hz - 7400 Hz).
    2. Sustracción espectral adaptativa (Wiener suave).
    """
    nyq = 0.5 * SAMPLE_RATE
    b, a = butter(4, [FMIN_VOZ / nyq, FMAX_VOZ / nyq], btype="band")
    if len(y) > 40:
        y = filtfilt(b, a, y).astype(np.float32)

    stft = librosa.stft(y, n_fft=512, hop_length=128)
    mag = np.abs(stft)
    fase = np.angle(stft)
    perfil_ruido = np.percentile(mag, 22, axis=1, keepdims=True)
    mag_limpia = np.maximum(mag - 1.9 * perfil_ruido, 0.02 * mag)
    y_limpia = librosa.istft(mag_limpia * np.exp(1j * fase), hop_length=128, length=len(y))
    return y_limpia.astype(np.float32)


def aislar_palabra_adaptativa(y: np.ndarray) -> tuple:
    """
    Limpia ruido estacionario y aísla la isla contigua de mayor energía vocal,
    ignorando clics o ruido de fondo en los bordes de la grabación.
    Retorna (y_palabra_normalizada, duracion_segundos).
    """
    if y is None or len(y) == 0:
        return np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32), 0.0

    y = (y - float(np.mean(y))).astype(np.float32)
    y_clean = _filtrar_y_limpiar_ruido(y)

    hop = 160  # 10 ms a 16 kHz
    rms = librosa.feature.rms(y=y_clean, frame_length=400, hop_length=hop)[0]
    kernel = np.ones(5, dtype=np.float32) / 5.0
    rms_sm = np.convolve(rms, kernel, mode="same")

    p15 = float(np.percentile(rms_sm, 15))
    p99 = float(np.percentile(rms_sm, 99))
    thr = max(p15 + 0.24 * (p99 - p15), 0.14 * float(np.max(rms_sm)))
    idx = np.where(rms_sm > thr)[0]

    if len(idx) >= 3:
        islas = []
        ini = idx[0]
        prev = idx[0]
        for k in idx[1:]:
            # Permite pausas breves intra-palabra (oclusivas p, t, k <= 130 ms)
            if k - prev > 13:
                islas.append((ini, prev))
                ini = k
            prev = k
        islas.append((ini, prev))

        mejor = max(islas, key=lambda seg: float(np.sum(rms_sm[seg[0]:seg[1] + 1] ** 2)))
        s0 = max(0, (mejor[0] - 3) * hop)
        s1 = min(len(y_clean), (mejor[1] + 4) * hop)
        y_word = y_clean[s0:s1]
    else:
        y_word = y_clean

    if len(y_word) < int(0.12 * SAMPLE_RATE):
        y_word = y_clean

    dur_seg = float(len(y_word) / float(SAMPLE_RATE))
    pico = float(np.max(np.abs(y_word)))
    if pico > 1e-6:
        y_word = y_word / pico

    return y_word.astype(np.float32), dur_seg


def empaquetar_longitud_fija(y_word: np.ndarray) -> np.ndarray:
    """Centra la palabra aislada en una ventana fija de 1.5 s (24,000 muestras)."""
    if len(y_word) < N_SAMPLES:
        pad_total = N_SAMPLES - len(y_word)
        pad_izq = pad_total // 2
        pad_der = pad_total - pad_izq
        return np.pad(y_word, (pad_izq, pad_der), mode="constant").astype(np.float32)
    return y_word[:N_SAMPLES].astype(np.float32)


def preprocesar_senal(y: np.ndarray) -> np.ndarray:
    """Pipeline completo que devuelve la palabra aislada y centrada en 1.5 s."""
    y_word, _ = aislar_palabra_adaptativa(y)
    return empaquetar_longitud_fija(y_word)


def extraer_espectrograma_mel(y: np.ndarray) -> np.ndarray:
    """Genera el Espectrograma Mel (150–7400 Hz, top_db=42) normalizado [0, 1]."""
    y_pe = np.append(y[0], y[1:] - 0.95 * y[:-1]).astype(np.float32) if len(y) > 1 else y
    S = librosa.feature.melspectrogram(
        y=y_pe, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=512, hop_length=256,
        fmin=FMIN_VOZ, fmax=FMAX_VOZ,
    )
    S_db = librosa.power_to_db(S, ref=np.max, top_db=TOP_DB_VOZ)
    S_norm = (S_db + TOP_DB_VOZ) / TOP_DB_VOZ
    return np.clip(S_norm, 0.0, 1.0).astype(np.float32)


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
    S_db = librosa.power_to_db(S, ref=np.max, top_db=TOP_DB_VOZ)

    fig, ax = plt.subplots(figsize=(6.2, 2.0), dpi=110)
    fig.patch.set_facecolor("#060e1f")
    ax.set_facecolor("#060e1f")
    img = librosa.display.specshow(
        S_db, sr=SAMPLE_RATE, hop_length=256, x_axis="time", y_axis="mel", ax=ax, cmap="ocean"
    )
    ax.set_title("Espectrograma Mel (150–7400 Hz · 42 dB)", color="#7dd3fc", fontsize=9.5, pad=5)
    ax.tick_params(colors="#7f9cc0", labelsize=7.5)
    ax.xaxis.label.set_color("#7f9cc0")
    ax.yaxis.label.set_color("#7f9cc0")
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color="#7f9cc0", labelsize=7)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#7f9cc0")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
