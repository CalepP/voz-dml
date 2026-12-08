# Reconocimiento de Comandos de Voz en Español (Deep Learning + Clustering)

Prototipo funcional para el proyecto de **Machine Learning y Ciencia de los Datos**:
- **Área:** Reconocimiento de voz
- **Problema:** Reconocer comandos de voz cortos en español (`encender`, `apagar`, `arriba`, `abajo`, `si`, `no`)
- **Modelo 1 (Aprendizaje Profundo):** Red Neuronal Convolucional (**CNN**) sobre Espectrogramas Mel con capas `Conv2D`, `MaxPooling2D`, `Dropout` y salida `Softmax`.
- **Modelo 2 (Aprendizaje No Supervisado):** **k-Means** (agrupamiento por centroides) + **DBSCAN** (detección de ruido/outliers) sobre vectores **MFCC** proyectados con PCA 2D.
- **Interfaz Web:** HTML5 + CSS3 + JavaScript (Web Audio API para grabar WAV PCM nativo sin depender de FFmpeg + Plotly.js para gráficos interactivos) conectada a **Python (FastAPI)**.

---

## Instalación rápida

1. Abre la carpeta `proyecto-voz-ml` en **Visual Studio Code**.
2. Abre una terminal y crea un entorno virtual (recomendado Python 3.10 o 3.11):
   ```bash
   python -m venv venv
   ```
   - En Windows: `venv\Scripts\activate`
   - En Mac/Linux: `source venv/bin/activate`
3. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

---

## Cómo ejecutar el prototipo

### Paso 1: Entrenar los modelos iniciales
Ejecuta el script de entrenamiento:
```bash
python backend/entrenar_todo.py
```
> **Nota:** Si todavía no han grabado voces en `backend/dataset/`, el script generará automáticamente un **dataset sintético de demostración** para que puedan probar toda la interfaz de inmediato. Luego pueden grabar sus propias voces desde la misma interfaz web (pestaña **Dataset y Validación**) y volver a entrenar.

### Paso 2: Iniciar el servidor FastAPI
```bash
uvicorn backend.main:app --reload
```

### Paso 3: Abrir la interfaz
Abre tu navegador y entra a:
**http://127.0.0.1:8000**

---

## Estructura del proyecto

- `backend/preprocesamiento.py`: Carga de audio WAV, recorte de silencios, normalización, extracción de Espectrograma Mel (CNN) y MFCC (Clustering).
- `backend/modelo_cnn.py`: Arquitectura y entrenamiento de la Red Neuronal Convolucional (Keras/TensorFlow).
- `backend/modelo_cluster.py`: Entrenamiento de k-Means, DBSCAN y PCA 2D para el mapa de clusters.
- `backend/entrenar_todo.py`: Orquesta el preprocesamiento, entrenamiento y guardado de métricas de validación.
- `backend/main.py`: API REST con FastAPI que sirve la web, recibe grabaciones y devuelve predicciones en tiempo real.
- `frontend/index.html`, `styles.css`, `app.js`: Interfaz moderna con visualizador de ondas, espectrograma en vivo, probabilidades Softmax, mapa de clusters interactivo y grabador de dataset.
