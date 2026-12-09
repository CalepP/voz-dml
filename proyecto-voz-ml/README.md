# VozML ES — Reconocimiento de Comandos de Voz en Español (100% Offline)

Prototipo funcional para la materia de **Ciencia de Datos y Machine Learning**:
- **Área:** Reconocimiento de voz (comandos cortos en español, 100% local sin internet).
- **Vocabulario base (16 comandos, extensible desde la interfaz):** `encender`, `apagar`, `arriba`, `abajo`, `si`, `no`, `izquierda`, `derecha`, `abrir`, `cerrar`, `pausa`, `detener`, `siguiente`, `anterior`, `ayuda`, `musica`.
- **Modelo 1 (Aprendizaje Profundo / Supervisado):** Arquitectura **CRNN** (`Conv2D` + `BiGRU` + `Softmax`) y **Ensamble Profundo calibrado** (`MLPClassifier` + `SVM-RBF` con votación suave) sobre un vector acústico de **228 rasgos temporales** (VAD universal, 6 tramos cronológicos y deltas de ataque), validado con `StratifiedGroupKFold` sin fuga de datos.
- **Modelo 2 (Aprendizaje No Supervisado):** **k-Means** (agrupamiento por centroides) + **DBSCAN** (detección de ruido/outliers) + **PCA 2D** sobre vectores **MFCC**.
- **Interfaz Web Offline:** HTML5 + CSS3 + JavaScript (Web Audio API para grabar WAV PCM 16-bit nativo sin FFmpeg + Plotly.js local) conectada a **Python (FastAPI)**.

---

## Instalación rápida

1. Abre la carpeta `proyecto-voz-ml`.
2. Crea y activa un entorno virtual:
   ```bash
   python -m venv venv
   ```
   - En Windows: `venv\Scripts\activate`
   - En Linux/Mac: `source venv/bin/activate`
3. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

---

## Cómo ejecutar el prototipo

### Paso 1: Entrenar o actualizar los modelos
```bash
python backend/entrenar_todo.py
```

### Paso 2: Iniciar el servidor FastAPI
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Paso 3: Abrir la interfaz
Abre tu navegador y entra a: **http://127.0.0.1:8000**

> En Windows también puedes ejecutar directamente `iniciar_windows.bat`.

---

## Cómo agregar más comandos

1. Abre la pestaña **3. Ingeniería y Dataset**.
2. En **Agregar nuevo comando al vocabulario**, escribe el nombre (por ejemplo: `volumen`, `luz`, `menu`) y haz clic en **+ Crear comando**.
3. Graba al menos **5 a 10 muestras reales** del nuevo comando y haz clic en **⚡ Reentrenar Modelo y Clustering**.

---

## Estructura del proyecto

- `backend/preprocesamiento.py`: Carga de audio WAV, detección de silencio (VAD), recorte, normalización, Espectrograma Mel (64 bandas) y MFCC.
- `backend/modelo_cnn.py`: Extractor de 228 rasgos en 6 tramos, arquitectura CRNN (Keras), Ensamble Profundo (MLP + SVM-RBF) y métricas por clase.
- `backend/modelo_cluster.py`: k-Means, DBSCAN (con detección de densidad por core points) y PCA 2D.
- `backend/entrenar_todo.py`: Orquesta la carga de audios reales, Data Augmentation x10 limpio, entrenamiento y guardado de artefactos.
- `backend/main.py`: API REST FastAPI (`/api/estado`, `/api/predecir`, `/api/comandos/crear`, `/api/dataset/guardar`, `/api/grabar-muestra`, `/api/reentrenar`).
- `frontend/index.html`, `styles.css`, `app.js`, `plotly-2.35.2.min.js`: Interfaz offline de 3 pestañas.
