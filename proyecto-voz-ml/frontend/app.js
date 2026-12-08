// Estado global
let estadoServidor = null;
let ultimoPuntoUsuario = null;

// --- Navegación por pestañas ---
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");

    // Reajustar gráficos Plotly al cambiar de pestaña
    if (btn.dataset.tab === "clusters" && estadoServidor) {
      dibujarMapaClusters(estadoServidor.mapa_clusters, ultimoPuntoUsuario);
    }
    if (btn.dataset.tab === "ingenieria" && estadoServidor) {
      dibujarPanelIngenieria(estadoServidor.metricas_cnn);
    }
  });
});

// --- Cargar estado inicial desde FastAPI ---
async function cargarEstado() {
  try {
    const res = await fetch("/api/estado");
    estadoServidor = await res.json();
    actualizarConteoDataset(estadoServidor.conteo_dataset);
    dibujarMapaClusters(estadoServidor.mapa_clusters, ultimoPuntoUsuario);
    dibujarPanelIngenieria(estadoServidor.metricas_cnn);
  } catch (err) {
    console.error("Error conectando con el backend:", err);
  }
}

// --- Grabación de audio en formato WAV PCM 16-bit nativo (sin FFmpeg) ---
async function grabarAudioWav(duracionMs = 1500, animarCanvas = true) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const source = audioCtx.createMediaStreamSource(stream);
  const analyser = audioCtx.createAnalyser();
  analyser.fftSize = 1024;

  const processor = audioCtx.createScriptProcessor(4096, 1, 1);
  const chunks = [];

  processor.onaudioprocess = (e) => {
    chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  };

  source.connect(analyser);
  analyser.connect(processor);
  processor.connect(audioCtx.destination);

  let animando = true;
  if (animarCanvas) {
    dibujarOndaEnVivo(analyser, () => animando);
  }

  await new Promise((resolve) => setTimeout(resolve, duracionMs));
  animando = false;

  processor.disconnect();
  analyser.disconnect();
  source.disconnect();
  stream.getTracks().forEach((t) => t.stop());

  const sampleRate = audioCtx.sampleRate;
  await audioCtx.close();

  const samples = combinarBuffers(chunks);
  return codificarWavPCM(samples, sampleRate);
}

function combinarBuffers(chunks) {
  const totalLen = chunks.reduce((acc, arr) => acc + arr.length, 0);
  const result = new Float32Array(totalLen);
  let offset = 0;
  for (const arr of chunks) {
    result.set(arr, offset);
    offset += arr.length;
  }
  return result;
}

function codificarWavPCM(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([view], { type: "audio/wav" });
}

function dibujarOndaEnVivo(analyser, seguir) {
  const canvas = document.getElementById("waveCanvas");
  const ctx = canvas.getContext("2d");
  const dataArray = new Uint8Array(analyser.fftSize);

  function frame() {
    if (!seguir()) {
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      return;
    }
    requestAnimationFrame(frame);
    analyser.getByteTimeDomainData(dataArray);

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#38bdf8";
    ctx.beginPath();

    const slice = canvas.width / dataArray.length;
    let x = 0;
    for (let i = 0; i < dataArray.length; i++) {
      const y = (dataArray[i] / 128.0) * (canvas.height / 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      x += slice;
    }
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
  }
  frame();
}

// --- Enviar audio al servidor para predicción ---
async function enviarParaPrediccion(blobWav, nombre = "grabacion.wav") {
  const estado = document.getElementById("estadoGrabacion");
  estado.textContent = "Analizando audio con CNN y Clustering...";

  const formData = new FormData();
  formData.append("archivo", blobWav, nombre);

  try {
    const res = await fetch("/api/predecir", { method: "POST", body: formData });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    mostrarResultados(data);
    estado.textContent = "Análisis completado.";
  } catch (err) {
    estado.textContent = "Error al analizar: " + err.message;
  }
}

function mostrarResultados(data) {
  const { cnn, clustering, espectrograma_b64 } = data;

  document.getElementById("comandoDetectado").textContent = cnn.comando;
  document.getElementById("confianzaValor").textContent = `${(cnn.confianza * 100).toFixed(1)}%`;

  // Alerta de DBSCAN / Clustering
  const pill = document.getElementById("alertaRuido");
  pill.classList.remove("hidden", "ok", "warn");
  if (clustering.es_outlier_ruido) {
    pill.classList.add("warn");
    pill.textContent = `⚠️ DBSCAN/Distancia: Audio marcado como posible ruido u outlier (Cluster k-Means #${clustering.cluster_kmeans}, dist=${clustering.distancia_centroide}).`;
  } else {
    pill.classList.add("ok");
    pill.textContent = `✅ Clustering: Audio consistente asignado al Cluster k-Means #${clustering.cluster_kmeans} (dist=${clustering.distancia_centroide}).`;
  }

  // Barras Softmax
  const contBarras = document.getElementById("barrasProbabilidad");
  contBarras.innerHTML = cnn.probabilidades
    .map(
      (p) => `
      <div class="prob-item">
        <div class="prob-head">
          <span>${p.comando.toUpperCase()}</span>
          <strong>${(p.probabilidad * 100).toFixed(1)}%</strong>
        </div>
        <div class="prob-bar-bg">
          <div class="prob-bar-fill" style="width: ${(p.probabilidad * 100).toFixed(1)}%"></div>
        </div>
      </div>`
    )
    .join("");

  // Espectrograma
  document.getElementById("contenedorSpec").innerHTML = `<img src="data:image/png;base64,${espectrograma_b64}" alt="Espectrograma Mel" />`;

  // Actualizar punto en el mapa de clusters
  ultimoPuntoUsuario = clustering;
  if (estadoServidor) {
    dibujarMapaClusters(estadoServidor.mapa_clusters, ultimoPuntoUsuario);
  }
}

// --- Eventos de grabación y carga de archivo ---
const btnGrabar = document.getElementById("btnGrabar");
btnGrabar.addEventListener("click", async () => {
  try {
    btnGrabar.classList.add("recording");
    btnGrabar.disabled = true;
    document.getElementById("estadoGrabacion").textContent = "Escuchando... habla ahora (1.5s)";
    const wavBlob = await grabarAudioWav(1500, true);
    btnGrabar.classList.remove("recording");
    btnGrabar.disabled = false;
    await enviarParaPrediccion(wavBlob);
  } catch (err) {
    btnGrabar.classList.remove("recording");
    btnGrabar.disabled = false;
    document.getElementById("estadoGrabacion").textContent = "Permite el acceso al micrófono para grabar.";
  }
});

document.getElementById("inputWav").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  document.getElementById("nombreArchivo").textContent = file.name;
  await enviarParaPrediccion(file, file.name);
});

// --- Grabar muestra para el Dataset y Reentrenar ---
document.getElementById("btnGrabarDataset").addEventListener("click", async () => {
  const cmd = document.getElementById("selectComando").value;
  const estado = document.getElementById("estadoDataset");
  estado.textContent = `Grabando comando "${cmd}" (1.5s)...`;
  try {
    const wavBlob = await grabarAudioWav(1500, false);
    const formData = new FormData();
    formData.append("comando", cmd);
    formData.append("archivo", wavBlob, `${cmd}.wav`);
    const res = await fetch("/api/dataset/guardar", { method: "POST", body: formData });
    const data = await res.json();
    estado.textContent = `✅ ${data.mensaje} (Total en clase: ${data.total_clase})`;
    await cargarEstado();
  } catch (err) {
    estado.textContent = "Error al grabar muestra: " + err.message;
  }
});

document.getElementById("btnReentrenar").addEventListener("click", async () => {
  const estado = document.getElementById("estadoEntrenamiento");
  estado.textContent = "Entrenando CNN y Clustering... espera unos segundos.";
  try {
    const res = await fetch("/api/reentrenar", { method: "POST" });
    const data = await res.json();
    estado.textContent = `✅ Listo. Nueva precisión: ${(data.metricas_cnn.accuracy_validacion * 100).toFixed(1)}%`;
    await cargarEstado();
  } catch (err) {
    estado.textContent = "Error al reentrenar: " + err.message;
  }
});

function actualizarConteoDataset(conteo) {
  const cont = document.getElementById("conteoClases");
  cont.innerHTML = Object.entries(conteo)
    .map(([cmd, n]) => `<div class="chip"><span>${cmd}</span><strong>${n}</strong></div>`)
    .join("");
}

// --- Gráficos Plotly ---
function dibujarMapaClusters(mapa, puntoUsuario) {
  if (!mapa || !mapa.puntos) return;
  document.getElementById("kpiSilhouette").textContent = mapa.silhouette_score;
  document.getElementById("kpiOutliers").textContent = mapa.dbscan_outliers_detectados;

  const porCluster = {};
  mapa.puntos.forEach((p) => {
    const key = `Cluster ${p.cluster_kmeans}`;
    if (!porCluster[key]) porCluster[key] = { x: [], y: [], text: [] };
    porCluster[key].x.push(p.x);
    porCluster[key].y.push(p.y);
    porCluster[key].text.push(`Real: ${p.comando_real}<br>Outlier DBSCAN: ${p.es_outlier_dbscan ? "Sí" : "No"}`);
  });

  const traces = Object.entries(porCluster).map(([nombre, d]) => ({
    x: d.x, y: d.y, text: d.text,
    mode: "markers", type: "scatter", name: nombre,
    marker: { size: 9, opacity: 0.85 }
  }));

  // Centroides k-Means
  if (mapa.centroides_2d) {
    traces.push({
      x: mapa.centroides_2d.map((c) => c.x),
      y: mapa.centroides_2d.map((c) => c.y),
      mode: "markers", type: "scatter", name: "Centroides k-Means",
      marker: { symbol: "x", size: 13, color: "#ffffff", line: { width: 2 } }
    });
  }

  // Punto del usuario
  if (puntoUsuario) {
    traces.push({
      x: [puntoUsuario.x],
      y: [puntoUsuario.y],
      mode: "markers", type: "scatter", name: "Tu última voz",
      marker: { symbol: "star", size: 18, color: "#facc15", line: { color: "#000", width: 1.5 } }
    });
  }

  Plotly.newPlot("plotClusters", traces, {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#0f172a",
    font: { color: "#e2e8f0" },
    margin: { t: 20, l: 45, r: 20, b: 40 },
    xaxis: { title: "Componente Principal 1 (PCA)", gridcolor: "#1e293b" },
    yaxis: { title: "Componente Principal 2 (PCA)", gridcolor: "#1e293b" }
  }, { responsive: true });
}

function dibujarPanelIngenieria(metricas) {
  if (!metricas) return;
  document.getElementById("infoTipoModelo").textContent = `Arquitectura activa: ${metricas.tipo_modelo}`;
  document.getElementById("kpiAccuracy").textContent = `${(metricas.accuracy_validacion * 100).toFixed(1)}%`;

  // Curvas de entrenamiento vs validación (control de sobreajuste)
  const h = metricas.historial || {};
  const epochs = (h.accuracy || []).map((_, i) => i + 1);
  Plotly.newPlot("plotCurvas", [
    { x: epochs, y: h.accuracy || [], mode: "lines+markers", name: "Entrenamiento", line: { color: "#38bdf8" } },
    { x: epochs, y: h.val_accuracy || [], mode: "lines+markers", name: "Validación", line: { color: "#a855f7" } }
  ], {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#0f172a",
    font: { color: "#e2e8f0" },
    margin: { t: 25, l: 45, r: 15, b: 35 },
    title: { text: "Precisión por Época", font: { size: 13 } },
    xaxis: { title: "Época", gridcolor: "#1e293b" },
    yaxis: { title: "Accuracy", range: [0, 1.05], gridcolor: "#1e293b" }
  }, { responsive: true });

  // Matriz de confusión
  Plotly.newPlot("plotConfusion", [{
    z: metricas.matriz_confusion,
    x: metricas.clases,
    y: metricas.clases,
    type: "heatmap",
    colorscale: "Purples"
  }], {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#0f172a",
    font: { color: "#e2e8f0" },
    margin: { t: 20, l: 70, r: 20, b: 50 },
    xaxis: { title: "Predicción del Modelo" },
    yaxis: { title: "Comando Real", autorange: "reversed" }
  }, { responsive: true });
}

// Iniciar
cargarEstado();
