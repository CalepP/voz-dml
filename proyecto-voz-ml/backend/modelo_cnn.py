import os
import json
import pickle
import warnings
import numpy as np
import librosa
from scipy.fft import dct
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.exceptions import ConvergenceWarning

from backend.preprocesamiento import SAMPLE_RATE, FMIN_VOZ, FMAX_VOZ, TOP_DB_VOZ, normalizar_nombre_comando

try:
    import vosk as _vosk
    _vosk.SetLogLevel(-1)
    VOSK_DISPONIBLE = True
except ImportError:
    VOSK_DISPONIBLE = False

# Equivalencias ortográficas con tilde para el decodificador fonético en español
_ALIAS_FONETICOS_ES = {
    "si": ["sí", "si"],
    "musica": ["música", "musica"],
    "menu": ["menú", "menu"],
    "camara": ["cámara", "camara"],
    "detener": ["detener", "parar"],
    "encender": ["encender", "prender"],
}

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
    TF_DISPONIBLE = True
except ImportError:
    TF_DISPONIBLE = False


def extraer_rasgos_acusticos(y_word: np.ndarray, dur_seg: float = None) -> np.ndarray:
    """
    Extractor de 284 rasgos invariantes a sesión y micrófono sobre la palabra aislada:
      - Pre-énfasis (0.95) para realzar consonantes críticas (s, c, r, p, t, k, b)
      - Espectrograma Mel 64 bandas con rango dinámico acotado a 42 dB
      - Normalización cepstral por emisión (CMVN) para eliminar sesgo de EQ/micrófono
      - 26 dims: timbre MFCC c1..c13 (media y desv. antes de CMVN)
      - 45 dims: deltas y delta-deltas globales (16 media + 16 std + 13 d2 std)
      - 160 dims: perfil temporal fino en 8 tramos (8 x [14 MFCC CMVN + 4 sub-bandas + ZCR + RMS])
      - 52 dims: deltas en 4 tramos (transiciones entre sílabas)
      - 1 dim: duración real de la palabra aislada
    Total: 284 dimensiones (float32).
    """
    if y_word is None or len(y_word) < 32:
        return np.zeros(284, dtype=np.float32)

    if dur_seg is None:
        dur_seg = float(len(y_word) / float(SAMPLE_RATE))

    y_pe = np.append(y_word[0], y_word[1:] - 0.95 * y_word[:-1]).astype(np.float32)

    S = librosa.feature.melspectrogram(
        y=y_pe, sr=SAMPLE_RATE, n_mels=64, n_fft=512, hop_length=160,
        fmin=FMIN_VOZ, fmax=FMAX_VOZ,
    )
    S_db = librosa.power_to_db(S, ref=np.max, top_db=TOP_DB_VOZ)
    S_norm = np.clip((S_db + TOP_DB_VOZ) / TOP_DB_VOZ, 0.0, 1.0)

    mfcc = dct(S_norm, type=2, axis=0, norm="ortho")[:20, :]

    m_raw_mean = np.mean(mfcc[1:14, :], axis=1)
    m_raw_std = np.std(mfcc[1:14, :], axis=1)

    m_mean_all = np.mean(mfcc, axis=1, keepdims=True)
    m_std_all = np.std(mfcc, axis=1, keepdims=True) + 1e-5
    mfcc_cmvn = (mfcc - m_mean_all) / m_std_all

    if mfcc_cmvn.shape[1] > 2:
        d1 = np.diff(mfcc_cmvn, axis=1)
        d2 = np.diff(d1, axis=1) if d1.shape[1] > 1 else np.zeros_like(d1)
    else:
        d1 = np.zeros_like(mfcc_cmvn)
        d2 = np.zeros_like(mfcc_cmvn)

    d1_mean = np.mean(d1[:16, :], axis=1)
    d1_std = np.std(d1[:16, :], axis=1)
    d2_std = np.std(d2[:13, :], axis=1)

    n_f = S_norm.shape[0]
    b1, b2, b3 = n_f // 4, n_f // 2, (3 * n_f) // 4
    zcr_frames = librosa.feature.zero_crossing_rate(y_word, frame_length=400, hop_length=160)[0]
    rms_frames = librosa.feature.rms(y=y_word, frame_length=400, hop_length=160)[0]
    rms_frames = rms_frames / (float(np.max(rms_frames)) + 1e-6)

    tramos_m = np.array_split(mfcc_cmvn[:14, :], 8, axis=1)
    tramos_s = np.array_split(S_norm, 8, axis=1)
    tramos_z = np.array_split(zcr_frames, 8)
    tramos_r = np.array_split(rms_frames, 8)

    perfil_8 = []
    for tm, ts, tz, tr in zip(tramos_m, tramos_s, tramos_z, tramos_r):
        ms = np.mean(tm, axis=1) if tm.shape[1] > 0 else np.zeros(14, dtype=np.float32)
        if ts.shape[1] > 0:
            sb = np.array([
                float(np.mean(ts[:b1, :])),
                float(np.mean(ts[b1:b2, :])),
                float(np.mean(ts[b2:b3, :])),
                float(np.mean(ts[b3:, :])),
            ], dtype=np.float32)
        else:
            sb = np.zeros(4, dtype=np.float32)
        z_m = float(np.mean(tz)) if len(tz) > 0 else 0.0
        r_m = float(np.mean(tr)) if len(tr) > 0 else 0.0
        perfil_8.append(np.concatenate([ms, sb, [z_m, r_m]]))

    tramos_d1 = np.array_split(d1[:13, :], 4, axis=1)
    perfil_d1 = [
        np.mean(t, axis=1) if t.shape[1] > 0 else np.zeros(13, dtype=np.float32)
        for t in tramos_d1
    ]

    return np.concatenate(
        [m_raw_mean, m_raw_std, d1_mean, d1_std, d2_std] + perfil_8 + perfil_d1 + [[float(dur_seg)]]
    ).astype(np.float32)


def extraer_features_invariantes(spec: np.ndarray) -> np.ndarray:
    """Respaldo desde espectrograma si se llama sin onda aislada."""
    energia_col = np.mean(spec, axis=0)
    e_min, e_max = float(np.min(energia_col)), float(np.max(energia_col))
    if e_max - e_min > 1e-6:
        activos = np.where(energia_col > e_min + (e_max - e_min) * 0.25)[0]
        spec_voz = spec[:, activos[0]:activos[-1] + 1] if len(activos) >= 4 else spec
    else:
        spec_voz = spec

    mfcc = dct(spec_voz, type=2, axis=0, norm="ortho")[:20, :]
    m_raw_mean = np.mean(mfcc[1:14, :], axis=1)
    m_raw_std = np.std(mfcc[1:14, :], axis=1)
    mfcc_cmvn = (mfcc - np.mean(mfcc, axis=1, keepdims=True)) / (np.std(mfcc, axis=1, keepdims=True) + 1e-5)

    d1 = np.diff(mfcc_cmvn, axis=1) if mfcc_cmvn.shape[1] > 2 else np.zeros_like(mfcc_cmvn)
    d2 = np.diff(d1, axis=1) if d1.shape[1] > 1 else np.zeros_like(d1)
    d1_mean = np.mean(d1[:16, :], axis=1)
    d1_std = np.std(d1[:16, :], axis=1)
    d2_std = np.std(d2[:13, :], axis=1)

    n_f = spec_voz.shape[0]
    b1, b2, b3 = n_f // 4, n_f // 2, (3 * n_f) // 4
    perfil_8 = []
    for tm, ts in zip(np.array_split(mfcc_cmvn[:14, :], 8, axis=1), np.array_split(spec_voz, 8, axis=1)):
        ms = np.mean(tm, axis=1) if tm.shape[1] > 0 else np.zeros(14, dtype=np.float32)
        sb = np.array([
            float(np.mean(ts[:b1, :])), float(np.mean(ts[b1:b2, :])),
            float(np.mean(ts[b2:b3, :])), float(np.mean(ts[b3:, :])),
        ], dtype=np.float32) if ts.shape[1] > 0 else np.zeros(4, dtype=np.float32)
        perfil_8.append(np.concatenate([ms, sb, [0.0, float(np.mean(ts)) if ts.shape[1] > 0 else 0.0]]))

    perfil_d1 = [
        np.mean(t, axis=1) if t.shape[1] > 0 else np.zeros(13, dtype=np.float32)
        for t in np.array_split(d1[:13, :], 4, axis=1)
    ]
    dur_rel = float(spec_voz.shape[1] / max(1.0, spec.shape[1])) * 1.5
    return np.concatenate(
        [m_raw_mean, m_raw_std, d1_mean, d1_std, d2_std] + perfil_8 + perfil_d1 + [[dur_rel]]
    ).astype(np.float32)


def construir_crnn(input_shape, num_clases: int):
    """Arquitectura CRNN (CNN 2D + RNN Bidireccional GRU + Softmax)."""
    entradas = layers.Input(shape=input_shape)
    x = layers.Conv2D(24, (3, 3), activation="relu", padding="same")(entradas)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(48, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Permute((2, 1, 3))(x)
    x = layers.Reshape((-1, x.shape[2] * x.shape[3]))(x)

    x = layers.Bidirectional(layers.GRU(64, return_sequences=True))(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Bidirectional(layers.GRU(32))(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    salidas = layers.Dense(num_clases, activation="softmax")(x)

    model = models.Model(inputs=entradas, outputs=salidas)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def _dividir_honesto(X_arr, y, grupos=None):
    """Divide evitando fuga de datos entre copias aumentadas del mismo audio."""
    if grupos is not None:
        conteos_por_clase = [len(set(grupos[y == c])) for c in set(y.tolist())]
        min_grupos = min(conteos_por_clase) if conteos_por_clase else 0
        n_splits = min(5, min_grupos)
        if n_splits >= 2:
            try:
                sgkf = StratifiedGroupKFold(n_splits=n_splits)
                idx_tr, idx_val = next(sgkf.split(X_arr, y, grupos))
                return X_arr[idx_tr], X_arr[idx_val], y[idx_tr], y[idx_val]
            except Exception:
                pass
    return train_test_split(X_arr, y, test_size=0.2, random_state=42, stratify=y)


def _calcular_historial_real_mlp(X_train_sc, y_train, X_val_sc, y_val, epocas: int = 35):
    """Registra curvas reales de accuracy y loss por época sin valores sintéticos."""
    hist_acc, hist_val_acc, hist_loss, hist_val_loss = [], [], [], []
    mlp_monitor = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        alpha=0.6,
        max_iter=1,
        warm_start=True,
        random_state=42,
    )
    eps = 1e-12
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        for _ in range(epocas):
            mlp_monitor.fit(X_train_sc, y_train)
            tr_acc = float(accuracy_score(y_train, mlp_monitor.predict(X_train_sc)))
            va_acc = float(accuracy_score(y_val, mlp_monitor.predict(X_val_sc)))
            tr_loss = float(mlp_monitor.loss_)

            probs_val = np.clip(mlp_monitor.predict_proba(X_val_sc), eps, 1.0 - eps)
            va_loss = float(-np.mean(np.log(probs_val[np.arange(len(y_val)), y_val])))

            hist_acc.append(round(tr_acc, 4))
            hist_val_acc.append(round(va_acc, 4))
            hist_loss.append(round(tr_loss, 4))
            hist_val_loss.append(round(va_loss, 4))

    return {
        "accuracy": hist_acc,
        "val_accuracy": hist_val_acc,
        "loss": hist_loss,
        "val_loss": hist_val_loss,
    }


def _calcular_metricas_detalladas(y_val, preds, clases: list) -> dict:
    """Calcula precisión, recall y F1 por clase y promedios macro."""
    labels = list(range(len(clases)))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_val, preds, labels=labels, zero_division=0
    )
    por_clase = []
    for i, cmd in enumerate(clases):
        por_clase.append({
            "comando": cmd,
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "soporte": int(sup[i]),
        })
    return {
        "precision_macro": round(float(np.mean(prec)), 4),
        "recall_macro": round(float(np.mean(rec)), 4),
        "f1_macro": round(float(np.mean(f1)), 4),
        "metricas_por_clase": por_clase,
    }


def entrenar_modelo_profundo(
    X_spec: np.ndarray,
    y: np.ndarray,
    clases: list,
    dir_salida: str,
    grupos=None,
    X_feat: np.ndarray = None,
):
    os.makedirs(dir_salida, exist_ok=True)
    usar_crnn = TF_DISPONIBLE and os.environ.get("VOZML_USAR_CRNN", "0") == "1"

    if usar_crnn:
        X_train, X_val, y_train, y_val = _dividir_honesto(X_spec, y, grupos)
        X_train_cnn = X_train[..., np.newaxis]
        X_val_cnn = X_val[..., np.newaxis]
        modelo = construir_crnn(X_train_cnn.shape[1:], len(clases))
        early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
        hist = modelo.fit(
            X_train_cnn, y_train, validation_data=(X_val_cnn, y_val),
            epochs=35, batch_size=16, callbacks=[early_stop], verbose=1
        )
        preds = np.argmax(modelo.predict(X_val_cnn, verbose=0), axis=1)
        y_eval = y_val
        acc = float(accuracy_score(y_eval, preds))
        cm = confusion_matrix(y_eval, preds, labels=list(range(len(clases)))).tolist()
        modelo.save(os.path.join(dir_salida, "cnn_comandos.keras"))
        tipo_modelo = "CRNN (CNN 2D + RNN Bidireccional GRU — TensorFlow/Keras)"
        historial = {
            "accuracy": [round(float(v), 4) for v in hist.history.get("accuracy", [])],
            "val_accuracy": [round(float(v), 4) for v in hist.history.get("val_accuracy", [])],
            "loss": [round(float(v), 4) for v in hist.history.get("loss", [])],
            "val_loss": [round(float(v), 4) for v in hist.history.get("val_loss", [])],
        }
        dim_vector = None
    else:
        if X_feat is None:
            X_all_feat = np.array([extraer_features_invariantes(s) for s in X_spec])
        else:
            X_all_feat = X_feat
        dim_vector = int(X_all_feat.shape[1])

        X_train_feat, X_val_feat, y_train, y_val = _dividir_honesto(X_all_feat, y, grupos)
        scaler_hist = StandardScaler()
        X_tr_sc = scaler_hist.fit_transform(X_train_feat)
        X_va_sc = scaler_hist.transform(X_val_feat)
        historial = _calcular_historial_real_mlp(X_tr_sc, y_train, X_va_sc, y_val, epocas=35)

        def _crear_pipeline():
            mlp = MLPClassifier(
                hidden_layer_sizes=(256, 128),
                activation="relu",
                alpha=0.6,
                max_iter=500,
                random_state=42,
            )
            svm = CalibratedClassifierCV(
                SVC(C=10.0, kernel="rbf", gamma="scale", random_state=42),
                cv=3,
                ensemble=False,
            )
            return Pipeline([
                ("scaler", StandardScaler()),
                ("ensamble", VotingClassifier(
                    estimators=[("mlp", mlp), ("svm", svm)],
                    voting="soft",
                    weights=[1.0, 1.4],
                )),
            ])

        y_all = y
        conteos_por_clase = [len(set(grupos[y == c])) for c in set(y.tolist())] if grupos is not None else []
        n_splits = min(5, min(conteos_por_clase)) if conteos_por_clase else 0

        if grupos is not None and n_splits >= 2:
            sgkf = StratifiedGroupKFold(n_splits=n_splits)
            preds_oof = np.zeros_like(y_all)
            for idx_tr, idx_va in sgkf.split(X_all_feat, y_all, grupos):
                m_fold = _crear_pipeline()
                m_fold.fit(X_all_feat[idx_tr], y_all[idx_tr])
                preds_oof[idx_va] = m_fold.predict(X_all_feat[idx_va])
            y_eval, preds = y_all, preds_oof
        else:
            m_val = _crear_pipeline()
            m_val.fit(X_train_feat, y_train)
            y_eval, preds = y_val, m_val.predict(X_val_feat)

        acc = float(accuracy_score(y_eval, preds))
        cm = confusion_matrix(y_eval, preds, labels=list(range(len(clases)))).tolist()

        # Reentrenar modelo final con el 100% de los datos
        modelo = _crear_pipeline()
        modelo.fit(X_all_feat, y_all)

        with open(os.path.join(dir_salida, "mlp_respaldo.pkl"), "wb") as f:
            pickle.dump(modelo, f)
        tipo_modelo = f"Ensamble Profundo (MLP + SVM-RBF · {dim_vector} rasgos CMVN en 8 tramos)"

    detalles = _calcular_metricas_detalladas(y_eval, preds, clases)
    metricas = {
        "tipo_modelo": tipo_modelo,
        "clases": clases,
        "dimension_vector": dim_vector,
        "accuracy_validacion": round(acc, 4),
        "precision_macro": detalles["precision_macro"],
        "recall_macro": detalles["recall_macro"],
        "f1_macro": detalles["f1_macro"],
        "metricas_por_clase": detalles["metricas_por_clase"],
        "matriz_confusion": cm,
        "historial": historial,
        "distribucion_clases": {clases[i]: int(np.sum(y == i)) for i in range(len(clases))},
    }
    with open(os.path.join(dir_salida, "metricas_cnn.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)
    return metricas


class PredictorProfundo:
    def __init__(self, dir_modelos: str):
        self.dir_modelos = dir_modelos
        self.modelo = None
        self.es_keras = False
        self.clases = []
        self.metricas = {}
        self.vosk_model = None
        self._gramatica_vosk = None
        self._mapa_palabras_clase = {}
        self.cargar()

    def _cargar_vosk(self):
        self.vosk_model = None
        self._gramatica_vosk = None
        self._mapa_palabras_clase = {}
        if not VOSK_DISPONIBLE or not self.clases:
            return
        ruta_vosk = os.path.join(self.dir_modelos, "vosk-es")
        if not os.path.isdir(os.path.join(ruta_vosk, "am")):
            return
        try:
            ruta_carga = ruta_vosk
            try:
                rel = os.path.relpath(ruta_vosk, os.getcwd())
                if rel and os.path.isdir(rel) and all(ord(c) < 128 for c in rel):
                    ruta_carga = rel
            except ValueError:
                pass
            if os.name == "nt" and any(ord(c) >= 128 for c in ruta_carga):
                import ctypes
                buf = ctypes.create_unicode_buffer(512)
                if ctypes.windll.kernel32.GetShortPathNameW(ruta_vosk, buf, 512) > 0:
                    ruta_carga = buf.value
            self.vosk_model = _vosk.Model(ruta_carga)
            vocab = []
            for cmd in self.clases:
                variantes = _ALIAS_FONETICOS_ES.get(cmd, [cmd])
                for v in variantes:
                    v_low = v.lower()
                    if v_low not in vocab:
                        vocab.append(v_low)
                    self._mapa_palabras_clase[v_low] = cmd
                    self._mapa_palabras_clase[normalizar_nombre_comando(v_low)] = cmd
            vocab.append("[unk]")
            self._gramatica_vosk = json.dumps(vocab, ensure_ascii=False)
        except Exception as e:
            print(f"[AVISO] No se pudo cargar Vosk offline: {e}")
            self.vosk_model = None

    def _decodificar_vosk(self, audio_16k: np.ndarray):
        """Reconocimiento fonético multi-hablante 100 % offline con gramática cerrada."""
        if self.vosk_model is None or not self._gramatica_vosk or audio_16k is None or len(audio_16k) == 0:
            return None, 0.0
        try:
            # Normalizar volumen suavemente y añadir un pequeño margen de silencio
            y = audio_16k.astype(np.float32)
            y = y - float(np.mean(y))
            pico = float(np.max(np.abs(y)))
            if pico > 1e-5:
                y = y / pico * 0.85
            pad = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
            y_pad = np.concatenate([pad, y, pad])
            pcm16 = np.clip(y_pad * 32767.0, -32768, 32767).astype(np.int16).tobytes()

            rec = _vosk.KaldiRecognizer(self.vosk_model, SAMPLE_RATE, self._gramatica_vosk)
            rec.SetWords(True)
            rec.AcceptWaveform(pcm16)
            res = json.loads(rec.FinalResult())

            palabras = res.get("result", [])
            mejor_cmd, mejor_conf = None, 0.0
            for item in palabras:
                w = (item.get("word") or "").strip().lower()
                if not w or w == "[unk]":
                    continue
                cmd = self._mapa_palabras_clase.get(w) or self._mapa_palabras_clase.get(normalizar_nombre_comando(w))
                conf = float(item.get("conf", 0.0))
                if cmd and conf > mejor_conf:
                    mejor_cmd, mejor_conf = cmd, conf
            if mejor_cmd:
                return mejor_cmd, mejor_conf

            texto = (res.get("text") or "").strip().lower()
            for tok in texto.split():
                if tok == "[unk]":
                    continue
                cmd = self._mapa_palabras_clase.get(tok) or self._mapa_palabras_clase.get(normalizar_nombre_comando(tok))
                if cmd:
                    return cmd, 0.85
            return None, 0.0
        except Exception:
            return None, 0.0

    def cargar(self):
        ruta_metricas = os.path.join(self.dir_modelos, "metricas_cnn.json")
        if os.path.exists(ruta_metricas):
            with open(ruta_metricas, "r", encoding="utf-8") as f:
                self.metricas = json.load(f)
                self.clases = self.metricas.get("clases", [])

        ruta_keras = os.path.join(self.dir_modelos, "cnn_comandos.keras")
        ruta_pkl = os.path.join(self.dir_modelos, "mlp_respaldo.pkl")

        if TF_DISPONIBLE and os.environ.get("VOZML_USAR_CRNN", "0") == "1" and os.path.exists(ruta_keras):
            self.modelo = tf.keras.models.load_model(ruta_keras)
            self.es_keras = True
        elif os.path.exists(ruta_pkl):
            with open(ruta_pkl, "rb") as f:
                self.modelo = pickle.load(f)
            self.es_keras = False
        elif TF_DISPONIBLE and os.path.exists(ruta_keras):
            self.modelo = tf.keras.models.load_model(ruta_keras)
            self.es_keras = True

        self._cargar_vosk()

    def predecir(
        self,
        espectrograma: np.ndarray,
        y_word: np.ndarray = None,
        dur_seg: float = None,
        audio_raw: np.ndarray = None,
    ) -> dict:
        if self.modelo is None:
            raise RuntimeError("No hay modelo entrenado. Ejecuta primero: python backend/entrenar_todo.py")

        if self.es_keras:
            entrada = espectrograma[np.newaxis, ..., np.newaxis]
            probs_sup = np.asarray(self.modelo.predict(entrada, verbose=0)[0], dtype=np.float64)
        else:
            if y_word is not None:
                entrada = extraer_rasgos_acusticos(y_word, dur_seg).reshape(1, -1)
            else:
                entrada = extraer_features_invariantes(espectrograma).reshape(1, -1)
            probs_sup = np.asarray(self.modelo.predict_proba(entrada)[0], dtype=np.float64)

        probs = probs_sup.copy()
        audio_asr = audio_raw if (audio_raw is not None and len(audio_raw) > 0) else y_word
        cmd_asr, conf_asr = self._decodificar_vosk(audio_asr)
        if cmd_asr in self.clases and conf_asr >= 0.45:
            idx_asr = self.clases.index(cmd_asr)
            n_cls = len(self.clases)
            # Distribución calibrada del decodificador acústico profundo multi-hablante
            p_asr = np.full(n_cls, (1.0 - min(0.98, conf_asr)) / max(1, n_cls - 1), dtype=np.float64)
            p_asr[idx_asr] = min(0.98, conf_asr)
            # Fusión probabilística: prioriza coincidencia fonética multi-voz conservando aporte del ensamble
            probs = 0.25 * probs_sup + 0.75 * p_asr
            probs = probs / (float(np.sum(probs)) + 1e-12)

        idx_max = int(np.argmax(probs))
        comando = self.clases[idx_max]
        confianza = float(probs[idx_max])

        probabilidades = [
            {"comando": self.clases[i], "probabilidad": round(float(probs[i]), 4)}
            for i in range(len(self.clases))
        ]
        probabilidades.sort(key=lambda x: x["probabilidad"], reverse=True)

        return {
            "comando": comando,
            "confianza": round(confianza, 4),
            "probabilidades": probabilidades,
        }
