import os
import json
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score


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
    # Estimamos eps a partir de la distancia promedio al centroide más cercano
    dists_a_centroide = np.min(kmeans.transform(X_scaled), axis=1)
    eps_estimado = float(np.percentile(dists_a_centroide, 75))
    umbral_outlier = float(np.percentile(dists_a_centroide, 95) * 1.25)

    dbscan = DBSCAN(eps=max(0.5, eps_estimado), min_samples=4)
    etiquetas_db = dbscan.fit_predict(X_scaled)
    num_outliers = int(np.sum(etiquetas_db == -1))

    artefactos = {
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans,
        "umbral_outlier": umbral_outlier,
        "clases": clases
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
            "comando_real": clases[int(y_real[i])]
        })

    resumen = {
        "k": k,
        "silhouette_score": round(sil_score, 4),
        "dbscan_eps": round(eps_estimado, 3),
        "dbscan_outliers_detectados": num_outliers,
        "centroides_2d": [
            {"cluster": i, "x": round(float(c[0]), 4), "y": round(float(c[1]), 4)}
            for i, c in enumerate(centroides_2d)
        ],
        "puntos": puntos_mapa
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

        x_scaled = scaler.transform(vector_mfcc.reshape(1, -1))
        punto_2d = pca.transform(x_scaled)[0]
        cluster_id = int(kmeans.predict(x_scaled)[0])
        dist_centroide = float(np.min(kmeans.transform(x_scaled)))
        es_ruido = bool(dist_centroide > umbral_outlier)

        return {
            "x": round(float(punto_2d[0]), 4),
            "y": round(float(punto_2d[1]), 4),
            "cluster_kmeans": cluster_id,
            "distancia_centroide": round(dist_centroide, 3),
            "es_outlier_ruido": es_ruido
        }
