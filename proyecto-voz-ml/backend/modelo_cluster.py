import os
import io
import base64
import json
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score


def _generar_dendrograma_base64(X_scaled: np.ndarray, y_real: np.ndarray, clases: list) -> str:
    """
    Genera un Dendrograma de Clustering Jerárquico Aglomerativo (AGNES / Ward)
    sobre los centroides acústicos estandarizados de cada comando.
    """
    centroides = []
    etiquetas = []
    for idx, cmd in enumerate(clases):
        mask = (y_real == idx)
        if np.any(mask):
            centroides.append(np.mean(X_scaled[mask], axis=0))
            etiquetas.append(cmd)

    if len(centroides) < 2:
        return ""

    Z = linkage(np.array(centroides), method="ward", metric="euclidean")
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=120)
    fig.patch.set_facecolor("#070d19")
    ax.set_facecolor("#070d19")

    dendrogram(
        Z,
        labels=etiquetas,
        ax=ax,
        leaf_rotation=30,
        leaf_font_size=9,
        color_threshold=0.7 * max(Z[:, 2]),
        above_threshold_color="#60a5fa",
    )
    ax.set_title("Dendrograma — Clustering Jerárquico Aglomerativo (Ward · Distancia Euclídea)", color="#f1f5f9", fontsize=10.5, pad=10)
    ax.set_ylabel("Distancia Euclídea", color="#94a3b8", fontsize=9)
    ax.tick_params(axis="x", colors="#cbd5e1", labelsize=8.5)
    ax.tick_params(axis="y", colors="#94a3b8", labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    ax.grid(axis="y", color="#172542", linestyle="--", alpha=0.7)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def entrenar_modelos_clustering(X_mfcc: np.ndarray, y_real: np.ndarray, clases: list, dir_salida: str):
    """
    Entrena los modelos de Aprendizaje No Supervisado:
    1. Estandarización Z-score (requerida para métricas de distancia euclídea).
    2. k-Means para agrupar los audios sin etiquetas en k clusters.
    3. DBSCAN para identificar regiones densas y detectar outliers/ruido.
    4. PCA a 2 componentes para visualizar los clusters en la interfaz web.
    """
    os.makedirs(dir_salida, exist_ok=True)
    k = len(clases)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_mfcc)

    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)

    # k-Means
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    etiquetas_km = kmeans.fit_predict(X_scaled)
    centroides_2d = pca.transform(kmeans.cluster_centers_)

    sil_score = float(silhouette_score(X_scaled, etiquetas_km)) if len(set(etiquetas_km)) > 1 else 0.0

    # DBSCAN (basado en densidad para detección de ruido/outliers)
    dists_a_centroide = np.min(kmeans.transform(X_scaled), axis=1)
    eps_estimado = float(max(0.5, np.percentile(dists_a_centroide, 75)))
    umbral_outlier = float(np.percentile(dists_a_centroide, 95) * 1.25)

    dbscan = DBSCAN(eps=eps_estimado, min_samples=4)
    etiquetas_db = dbscan.fit_predict(X_scaled)
    num_outliers = int(np.sum(etiquetas_db == -1))

    core_indices = getattr(dbscan, "core_sample_indices_", np.array([], dtype=int))
    core_points = X_scaled[core_indices].astype(np.float32) if len(core_indices) > 0 else np.empty((0, X_scaled.shape[1]), dtype=np.float32)

    artefactos = {
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans,
        "umbral_outlier": umbral_outlier,
        "dbscan_eps": eps_estimado,
        "core_points": core_points,
        "clases": clases,
    }
    with open(os.path.join(dir_salida, "clustering_modelos.pkl"), "wb") as f:
        pickle.dump(artefactos, f)

    puntos_mapa = []
    for i in range(len(X_2d)):
        puntos_mapa.append({
            "x": round(float(X_2d[i, 0]), 4),
            "y": round(float(X_2d[i, 1]), 4),
            "cluster_kmeans": int(etiquetas_km[i]),
            "es_outlier_dbscan": bool(etiquetas_db[i] == -1),
            "comando_real": clases[int(y_real[i])],
        })

    dendrograma_b64 = _generar_dendrograma_base64(X_scaled, y_real, clases)

    resumen = {
        "k": k,
        "silhouette_score": round(sil_score, 4),
        "dbscan_eps": round(eps_estimado, 3),
        "dbscan_outliers_detectados": num_outliers,
        "centroides_2d": [
            {"cluster": i, "x": round(float(c[0]), 4), "y": round(float(c[1]), 4)}
            for i, c in enumerate(centroides_2d)
        ],
        "puntos": puntos_mapa,
        "dendrograma_b64": dendrograma_b64,
    }

    with open(os.path.join(dir_salida, "mapa_clusters.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)

    return resumen


class AnalizadorClustering:
    def __init__(self, dir_modelos: str):
        self.dir_modelos = dir_modelos
        self.artefactos = None
        self.mapa = {}
        self.cargar()

    def cargar(self):
        ruta_pkl = os.path.join(self.dir_modelos, "clustering_modelos.pkl")
        ruta_json = os.path.join(self.dir_modelos, "mapa_clusters.json")
        if os.path.exists(ruta_pkl):
            with open(ruta_pkl, "rb") as f:
                self.artefactos = pickle.load(f)
        if os.path.exists(ruta_json):
            with open(ruta_json, "r", encoding="utf-8") as f:
                self.mapa = json.load(f)

    def proyectar_nuevo_audio(self, vector_mfcc: np.ndarray) -> dict:
        if self.artefactos is None:
            raise RuntimeError("No hay modelo de clustering entrenado.")

        scaler = self.artefactos["scaler"]
        pca = self.artefactos["pca"]
        kmeans = self.artefactos["kmeans"]
        umbral_outlier = self.artefactos["umbral_outlier"]
        dbscan_eps = self.artefactos.get("dbscan_eps", umbral_outlier)
        core_points = self.artefactos.get("core_points")

        x_scaled = scaler.transform(vector_mfcc.reshape(1, -1))
        punto_2d = pca.transform(x_scaled)[0]
        cluster_id = int(kmeans.predict(x_scaled)[0])
        dist_centroide = float(np.min(kmeans.transform(x_scaled)))

        fuera_densidad_dbscan = False
        if core_points is not None and len(core_points) > 0:
            dists_core = np.linalg.norm(core_points - x_scaled[0], axis=1)
            dist_min_core = float(np.min(dists_core))
            fuera_densidad_dbscan = bool(dist_min_core > dbscan_eps * 1.35)

        es_ruido = bool((dist_centroide > umbral_outlier) or fuera_densidad_dbscan)

        return {
            "x": round(float(punto_2d[0]), 4),
            "y": round(float(punto_2d[1]), 4),
            "cluster_kmeans": cluster_id,
            "distancia_centroide": round(dist_centroide, 3),
            "es_outlier_ruido": es_ruido,
        }
