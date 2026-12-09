import os
import json
import math
import time
import numpy as np

ESTADOS_RL = [
    "ALTA_LIMPIO",
    "ALTA_RUIDO",
    "MEDIA_LIMPIO",
    "MEDIA_RUIDO",
    "BAJA_LIMPIO",
    "BAJA_RUIDO",
]

ETIQUETAS_ESTADO = {
    "ALTA_LIMPIO": "Confianza Alta + Señal Limpia",
    "ALTA_RUIDO": "Confianza Alta + Outlier DBSCAN",
    "MEDIA_LIMPIO": "Confianza Media + Señal Limpia",
    "MEDIA_RUIDO": "Confianza Media + Outlier DBSCAN",
    "BAJA_LIMPIO": "Confianza Baja + Señal Limpia",
    "BAJA_RUIDO": "Confianza Baja + Outlier DBSCAN",
}

ACCIONES_RL = ["ACEPTAR", "CONFIRMAR", "RECHAZAR"]

DESCRIPCION_ACCION = {
    "ACEPTAR": "Ejecutar comando automáticamente",
    "CONFIRMAR": "Solicitar confirmación al usuario",
    "RECHAZAR": "Descartar entrada por ruido o baja confianza",
}


def clasificar_estado(confianza: float, es_outlier: bool, silencio_detectado: bool = False) -> str:
    """Mapea la observación acústica continua a uno de los 6 estados discretos del MDP."""
    if silencio_detectado:
        return "BAJA_RUIDO"
    if confianza >= 0.80:
        nivel = "ALTA"
    elif confianza >= 0.55:
        nivel = "MEDIA"
    else:
        nivel = "BAJA"
    canal = "RUIDO" if es_outlier else "LIMPIO"
    return f"{nivel}_{canal}"


def calcular_recompensa(accion: str, fue_correcto: bool, era_ruido: bool = False) -> float:
    """
    Función de recompensa R(s, a) del Proceso de Decisión de Markov (MDP):
      - Si el comando era válido y correcto: premiar ACEPTAR (+10), tolerar CONFIRMAR (+3), penalizar RECHAZAR (-8).
      - Si hubo error de predicción o ruido: premiar RECHAZAR (+10), premiar moderadamente CONFIRMAR (+2), penalizar ACEPTAR (-10).
    """
    if era_ruido or not fue_correcto:
        if accion == "RECHAZAR":
            return 10.0
        if accion == "CONFIRMAR":
            return 2.0
        return -10.0
    else:
        if accion == "ACEPTAR":
            return 10.0
        if accion == "CONFIRMAR":
            return 3.0
        return -8.0


class AgenteQLearning:
    """
    Agente de Aprendizaje por Refuerzo basado en Q-Learning tabular (MDP <S, A, T, R>)
    con políticas de exploración-explotación ε-greedy y Softmax (temperatura τ).

    Ecuación de actualización:
        Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_{a'} Q(s', a') - Q(s, a) ]
    """

    def __init__(self, dir_modelos: str):
        self.dir_modelos = dir_modelos
        self.ruta_archivo = os.path.join(dir_modelos, "agente_rl.json")
        self.alpha = 0.20
        self.gamma = 0.90
        self.epsilon = 0.10
        self.temperatura = 1.5
        self.estrategia = "epsilon_greedy"  # "epsilon_greedy" | "softmax"
        self.q_table = {s: {a: 0.0 for a in ACCIONES_RL} for s in ESTADOS_RL}
        self.episodios_entrenados = 0
        self.recompensa_acumulada_vivo = 0.0
        self.interacciones_vivo = 0
        self.curva_recompensa = []
        self.historial_vivo = []
        self.cargar()

    def cargar(self):
        if os.path.exists(self.ruta_archivo):
            with open(self.ruta_archivo, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.alpha = float(data.get("alpha", 0.20))
            self.gamma = float(data.get("gamma", 0.90))
            self.epsilon = float(data.get("epsilon", 0.10))
            self.temperatura = float(data.get("temperatura", 1.5))
            self.estrategia = data.get("estrategia", "epsilon_greedy")
            self.q_table = data.get("q_table", self.q_table)
            self.episodios_entrenados = int(data.get("episodios_entrenados", 0))
            self.recompensa_acumulada_vivo = float(data.get("recompensa_acumulada_vivo", 0.0))
            self.interacciones_vivo = int(data.get("interacciones_vivo", 0))
            self.curva_recompensa = data.get("curva_recompensa", [])
            self.historial_vivo = data.get("historial_vivo", [])
        else:
            self.entrenar_episodios(n_episodios=400)

    def guardar(self):
        os.makedirs(self.dir_modelos, exist_ok=True)
        with open(self.ruta_archivo, "w", encoding="utf-8") as f:
            json.dump(self.obtener_resumen(), f, ensure_ascii=False, indent=2)

    def seleccionar_accion(self, estado: str, explorar: bool = True, rng=None) -> tuple:
        """Elige una acción según la estrategia activa (ε-greedy o Softmax)."""
        if rng is None:
            rng = np.random.default_rng()
        q_vals = self.q_table.get(estado, {a: 0.0 for a in ACCIONES_RL})
        valores = np.array([q_vals[a] for a in ACCIONES_RL], dtype=np.float64)

        if not explorar:
            idx = int(np.argmax(valores))
            return ACCIONES_RL[idx], "explotacion"

        if self.estrategia == "softmax":
            tau = max(0.05, float(self.temperatura))
            shifted = (valores - np.max(valores)) / tau
            exp_v = np.exp(shifted)
            probs = exp_v / np.sum(exp_v)
            idx = int(rng.choice(len(ACCIONES_RL), p=probs))
            modo = "explotacion" if idx == int(np.argmax(valores)) else "exploracion_softmax"
            return ACCIONES_RL[idx], modo

        # Estrategia ε-greedy
        if float(rng.random()) < self.epsilon:
            idx = int(rng.integers(0, len(ACCIONES_RL)))
            return ACCIONES_RL[idx], "exploracion_epsilon"
        idx = int(np.argmax(valores))
        return ACCIONES_RL[idx], "explotacion"

    def decidir_en_vivo(self, confianza: float, es_outlier: bool, silencio_detectado: bool = False) -> dict:
        """Retorna la decisión del agente RL para una predicción en tiempo real."""
        estado = clasificar_estado(confianza, es_outlier, silencio_detectado)
        # En producción se explota la política aprendida (o con baja exploración ε si el usuario lo desea)
        accion, modo = self.seleccionar_accion(estado, explorar=False)
        q_estado = self.q_table.get(estado, {a: 0.0 for a in ACCIONES_RL})
        return {
            "estado": estado,
            "estado_legible": ETIQUETAS_ESTADO[estado],
            "accion": accion,
            "accion_descripcion": DESCRIPCION_ACCION[accion],
            "modo": modo,
            "q_valores": {a: round(float(q_estado[a]), 3) for a in ACCIONES_RL},
            "politica_optima": self.obtener_politica().get(estado, accion),
        }

    def actualizar_q(self, estado: str, accion: str, recompensa: float, siguiente_estado: str = None) -> float:
        """Aplica la ecuación de Q-Learning (Bellman iterativo)."""
        q_actual = float(self.q_table[estado][accion])
        if siguiente_estado and siguiente_estado in self.q_table:
            max_q_sig = max(self.q_table[siguiente_estado].values())
        else:
            max_q_sig = 0.0
        q_nuevo = q_actual + self.alpha * (recompensa + self.gamma * max_q_sig - q_actual)
        self.q_table[estado][accion] = round(float(q_nuevo), 4)
        return self.q_table[estado][accion]

    def registrar_retroalimentacion(
        self,
        estado: str,
        accion: str,
        fue_correcto: bool,
        era_ruido: bool = False,
        comando_predicho: str = "",
    ) -> dict:
        """Recibe retroalimentación real del usuario en vivo y actualiza la tabla Q(s, a)."""
        if estado not in self.q_table:
            raise ValueError(f"Estado RL inválido: {estado}")
        if accion not in ACCIONES_RL:
            raise ValueError(f"Acción RL inválida: {accion}")

        recompensa = calcular_recompensa(accion, fue_correcto=fue_correcto, era_ruido=era_ruido)
        # En flujo continuo de comandos, el valor esperado del siguiente estado s' es el promedio de V*(s')
        v_prom_siguiente = float(np.mean([max(self.q_table[s].values()) for s in ESTADOS_RL]))
        q_antes = float(self.q_table[estado][accion])
        q_despues = round(
            q_antes + self.alpha * (recompensa + self.gamma * v_prom_siguiente - q_antes),
            4,
        )
        self.q_table[estado][accion] = q_despues

        self.interacciones_vivo += 1
        self.recompensa_acumulada_vivo = round(self.recompensa_acumulada_vivo + recompensa, 2)
        registro = {
            "id": self.interacciones_vivo,
            "timestamp": time.strftime("%H:%M:%S"),
            "comando": comando_predicho,
            "estado": estado,
            "accion": accion,
            "fue_correcto": bool(fue_correcto),
            "era_ruido": bool(era_ruido),
            "recompensa": recompensa,
            "q_antes": round(q_antes, 3),
            "q_despues": round(q_despues, 3),
        }
        self.historial_vivo.insert(0, registro)
        self.historial_vivo = self.historial_vivo[:30]
        self.guardar()
        return registro

    def entrenar_episodios(
        self,
        n_episodios: int = 400,
        alpha: float = None,
        gamma: float = None,
        epsilon: float = None,
        estrategia: str = None,
        temperatura: float = None,
        reiniciar: bool = True,
    ) -> dict:
        """
        Entrena el agente Q-Learning en un entorno simulado basado en las probabilidades
        empíricas del sistema acústico (6 estados x 3 acciones, 8 pasos por episodio).
        """
        if alpha is not None:
            self.alpha = float(np.clip(alpha, 0.01, 1.0))
        if gamma is not None:
            self.gamma = float(np.clip(gamma, 0.0, 0.99))
        if epsilon is not None:
            self.epsilon = float(np.clip(epsilon, 0.0, 1.0))
        if temperatura is not None:
            self.temperatura = float(np.clip(temperatura, 0.1, 10.0))
        if estrategia in ("epsilon_greedy", "softmax"):
            self.estrategia = estrategia

        if reiniciar:
            self.q_table = {s: {a: 0.0 for a in ACCIONES_RL} for s in ESTADOS_RL}
            self.episodios_entrenados = 0
            self.curva_recompensa = []

        # Probabilidad empírica de que una entrada en cada estado corresponda a un comando válido correcto
        prob_acierto_por_estado = {
            "ALTA_LIMPIO": 0.96,
            "ALTA_RUIDO": 0.45,
            "MEDIA_LIMPIO": 0.72,
            "MEDIA_RUIDO": 0.25,
            "BAJA_LIMPIO": 0.30,
            "BAJA_RUIDO": 0.05,
        }
        probs_estados = np.array([0.34, 0.08, 0.22, 0.10, 0.12, 0.14])
        rng = np.random.default_rng(42 + self.episodios_entrenados)

        eps_original = self.epsilon
        temp_original = self.temperatura
        pasos_por_episodio = 8
        recompensas_bloque = []

        for ep in range(n_episodios):
            # Decaimiento progresivo de exploración a explotación durante el entrenamiento
            progreso = ep / max(1, n_episodios - 1)
            self.epsilon = max(0.05, eps_original * (1.0 - 0.75 * progreso))
            self.temperatura = max(0.25, temp_original * (1.0 - 0.75 * progreso))

            recompensa_ep = 0.0
            estado = str(rng.choice(ESTADOS_RL, p=probs_estados))
            for paso in range(pasos_por_episodio):
                accion, _ = self.seleccionar_accion(estado, explorar=True, rng=rng)
                es_valido = float(rng.random()) < prob_acierto_por_estado[estado]
                era_ruido = estado.endswith("RUIDO") and (not es_valido)
                recompensa = calcular_recompensa(accion, fue_correcto=es_valido, era_ruido=era_ruido)
                recompensa_ep += recompensa

                sig_estado = None if paso == pasos_por_episodio - 1 else str(rng.choice(ESTADOS_RL, p=probs_estados))
                self.actualizar_q(estado, accion, recompensa, siguiente_estado=sig_estado)
                if sig_estado is not None:
                    estado = sig_estado

            recompensas_bloque.append(recompensa_ep)
            # Guardar promedio cada 10 episodios para una curva limpia en Plotly
            if (ep + 1) % 10 == 0:
                self.curva_recompensa.append({
                    "episodio": self.episodios_entrenados + ep + 1,
                    "recompensa_media": round(float(np.mean(recompensas_bloque[-10:])), 2),
                })

        self.epsilon = eps_original
        self.temperatura = temp_original
        self.episodios_entrenados += n_episodios
        self.guardar()
        return self.obtener_resumen()

    def obtener_politica(self) -> dict:
        politica = {}
        for s in ESTADOS_RL:
            q_s = self.q_table.get(s, {a: 0.0 for a in ACCIONES_RL})
            mejor_a = max(ACCIONES_RL, key=lambda a: q_s.get(a, 0.0))
            politica[s] = mejor_a
        return politica

    def obtener_resumen(self) -> dict:
        politica = self.obtener_politica()
        matriz_q = [[round(float(self.q_table[s][a]), 2) for a in ACCIONES_RL] for s in ESTADOS_RL]
        return {
            "algoritmo": "Q-Learning Tabular (MDP + Política ε-greedy / Softmax)",
            "estados": ESTADOS_RL,
            "etiquetas_estado": ETIQUETAS_ESTADO,
            "acciones": ACCIONES_RL,
            "descripciones_accion": DESCRIPCION_ACCION,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "temperatura": self.temperatura,
            "estrategia": self.estrategia,
            "episodios_entrenados": self.episodios_entrenados,
            "recompensa_acumulada_vivo": self.recompensa_acumulada_vivo,
            "interacciones_vivo": self.interacciones_vivo,
            "q_table": self.q_table,
            "matriz_q": matriz_q,
            "politica_optima": politica,
            "curva_recompensa": self.curva_recompensa[-60:],
            "historial_vivo": self.historial_vivo,
        }
