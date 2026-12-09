import os
import json
import pickle
import warnings
import numpy as np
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

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
    TF_DISPONIBLE = True
except ImportError:
    TF_DISPONIBLE = False


def extraer_features_invariantes(spec: np.ndarray) -> np.ndarray:
    """
    Extractor robusto de 228 rasgos temporales e invariante al volumen y al
    desplazamiento temporal (alineado con la Tabla 5 del Informe Final):
      - VAD universal relativo: umbral = E_min + 0.22 * (E_max - E_min)
      - Estandarización interna z-score del segmento vocal activo
      - 40 dims: MFCC globales (media y desviación de 20 coeficientes)
      - 40 dims: Deltas globales (media y desviación de 20 coeficientes)
      - 108 dims: Perfil temporal en 6 tramos (6 x [15 MFCC + 3 bandas de energía])
      - 39 dims: Deltas de ataque y núcleo (primeros 3 de 4 tramos x 13)
      - 1 dim: Duración relativa del segmento vocal activo
      Total: 228 dimensiones (float32).
    """
    energia_col = np.mean(spec, axis=0)
    e_min = float(np.min(energia_col))
    e_max = float(np.max(energia_col))
    rango = e_max - e_min

    # VAD universal (funciona tanto en dB negativos como en [0, 1])
    if rango > 1e-6:
        umbral = e_min + rango * 0.22
        activos = np.where(energia_col > umbral)[0]
        if len(activos) >= 4:
            spec_voz = spec[:, activos[0]:activos[-1] + 1]
        else:
            spec_voz = spec
    else:
        spec_voz = spec

    # Normalización interna z-score del segmento vocal (invariante al volumen)
    s_std = float(np.std(spec_voz))
    if s_std > 1e-6:
        spec_norm = (spec_voz - float(np.mean(spec_voz))) / s_std
    else:
        spec_norm = spec_voz - float(np.mean(spec_voz))

    # 1. MFCC vía DCT tipo II (20 coeficientes) -> 40 dims
    mfcc = dct(spec_norm, type=2, axis=0, norm="ortho")[:20, :]
    m_mean = np.mean(mfcc, axis=1)
    m_std = np.std(mfcc, axis=1)

    # 2. Deltas (1ra derivada temporal) -> 40 dims
    if mfcc.shape[1] > 1:
        delta1 = np.diff(mfcc, axis=1)
        d1_mean = np.mean(delta1, axis=1)
        d1_std = np.std(delta1, axis=1)
    else:
        delta1 = np.zeros((20, 1), dtype=np.float32)
        d1_mean = np.zeros(20, dtype=np.float32)
        d1_std = np.zeros(20, dtype=np.float32)

    # 3. Perfil temporal en 6 tramos (6 x [15 MFCC + 3 bandas]) -> 108 dims
    n_f = spec_norm.shape[0]
    b1, b2 = n_f // 3, (2 * n_f) // 3
    tramos_mfcc = np.array_split(mfcc[:15, :], 6, axis=1)
    tramos_spec = np.array_split(spec_norm, 6, axis=1)
    perfil_6_tramos = []
    for t_m, t_s in zip(tramos_mfcc, tramos_spec):
        m_seg = np.mean(t_m, axis=1) if t_m.shape[1] > 0 else np.zeros(15, dtype=np.float32)
        if t_s.shape[1] > 0:
            bandas = np.array([
                float(np.mean(t_s[:b1, :])),
                float(np.mean(t_s[b1:b2, :])),
                float(np.mean(t_s[b2:, :])),
            ], dtype=np.float32)
        else:
            bandas = np.zeros(3, dtype=np.float32)
        perfil_6_tramos.append(np.concatenate([m_seg, bandas]))

    # 4. Deltas de ataque y núcleo (primeros 3 de 4 tramos x 13) -> 39 dims
    tramos_delta = np.array_split(delta1[:13, :], 4, axis=1)[:3]
    deltas_ataque = [
        np.mean(t, axis=1) if t.shape[1] > 0 else np.zeros(13, dtype=np.float32)
        for t in tramos_delta
    ]

    # 5. Duración relativa del segmento activo -> 1 dim
    dur_rel = np.array([float(spec_voz.shape[1] / max(1.0, spec.shape[1]))], dtype=np.float32)

    vector = np.concatenate(
        [m_mean, m_std, d1_mean, d1_std] + perfil_6_tramos + deltas_ataque + [dur_rel]
    ).astype(np.float32)
    return vector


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


def _dividir_honesto(X_spec, y, grupos=None):
    """Divide evitando fuga de datos entre copias aumentadas del mismo audio."""
    if grupos is not None:
        conteos_por_clase = [len(set(grupos[y == c])) for c in set(y.tolist())]
        min_grupos = min(conteos_por_clase) if conteos_por_clase else 0
        n_splits = min(5, min_grupos)
        if n_splits >= 2:
            try:
                sgkf = StratifiedGroupKFold(n_splits=n_splits)
                idx_tr, idx_val = next(sgkf.split(X_spec, y, grupos))
                return X_spec[idx_tr], X_spec[idx_val], y[idx_tr], y[idx_val]
            except Exception:
                pass
    return train_test_split(X_spec, y, test_size=0.2, random_state=42, stratify=y)


def _calcular_historial_real_mlp(X_train_sc, y_train, X_val_sc, y_val, epocas: int = 35):
    """Registra curvas reales de accuracy y loss por época sin valores sintéticos."""
    hist_acc, hist_val_acc, hist_loss, hist_val_loss = [], [], [], []
    mlp_monitor = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        alpha=0.5,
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


def entrenar_modelo_profundo(X_spec: np.ndarray, y: np.ndarray, clases: list, dir_salida: str, grupos=None):
    os.makedirs(dir_salida, exist_ok=True)
    X_train, X_val, y_train, y_val = _dividir_honesto(X_spec, y, grupos)

    if TF_DISPONIBLE and os.environ.get("VOZML_USAR_CRNN", "0") == "1":
        X_train_cnn = X_train[..., np.newaxis]
        X_val_cnn = X_val[..., np.newaxis]
        modelo = construir_crnn(X_train_cnn.shape[1:], len(clases))
        early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
        hist = modelo.fit(
            X_train_cnn, y_train, validation_data=(X_val_cnn, y_val),
            epochs=35, batch_size=16, callbacks=[early_stop], verbose=1
        )
        preds = np.argmax(modelo.predict(X_val_cnn, verbose=0), axis=1)
        acc = float(accuracy_score(y_val, preds))
        cm = confusion_matrix(y_val, preds, labels=list(range(len(clases)))).tolist()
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
        X_train_feat = np.array([extraer_features_invariantes(s) for s in X_train])
        X_val_feat = np.array([extraer_features_invariantes(s) for s in X_val])
        dim_vector = int(X_train_feat.shape[1])

        scaler_hist = StandardScaler()
        X_tr_sc = scaler_hist.fit_transform(X_train_feat)
        X_va_sc = scaler_hist.transform(X_val_feat)
        historial = _calcular_historial_real_mlp(X_tr_sc, y_train, X_va_sc, y_val, epocas=35)

        def _crear_pipeline():
            mlp = MLPClassifier(
                hidden_layer_sizes=(256, 128),
                activation="relu",
                alpha=0.5,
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
                    weights=[1.0, 1.3],
                )),
            ])

        # Validación cruzada honesta out-of-fold sobre todos los pliegues (sin fuga de datos)
        X_all_feat = np.array([extraer_features_invariantes(s) for s in X_spec])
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

        # Reentrenar modelo final con el 100% de los datos para máxima precisión en vivo
        modelo = _crear_pipeline()
        modelo.fit(X_all_feat, y_all)

        with open(os.path.join(dir_salida, "mlp_respaldo.pkl"), "wb") as f:
            pickle.dump(modelo, f)
        tipo_modelo = f"Ensamble Profundo (MLP + SVM-RBF · {dim_vector} rasgos en 6 tramos)"

    detalles = _calcular_metricas_detalladas(y_eval if not (TF_DISPONIBLE and os.environ.get("VOZML_USAR_CRNN", "0") == "1") else y_val, preds, clases)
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
        self.cargar()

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

    def predecir(self, espectrograma: np.ndarray) -> dict:
        if self.modelo is None:
            raise RuntimeError("No hay modelo entrenado. Ejecuta primero: python backend/entrenar_todo.py")

        if self.es_keras:
            entrada = espectrograma[np.newaxis, ..., np.newaxis]
            probs = self.modelo.predict(entrada, verbose=0)[0]
        else:
            entrada = extraer_features_invariantes(espectrograma).reshape(1, -1)
            probs = self.modelo.predict_proba(entrada)[0]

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
