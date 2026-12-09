// Estado global
let estadoServidor = null;
let ultimoPuntoUsuario = null;
let ultimaPrediccion = null;
let ultimasProbabilidades = [];
let mostrarTodasProbs = false;
let ultimaUrlAudio = null;

// --- Navegación por pestañas ---
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");

    if (btn.dataset.tab === "clusters" && estadoServidor) {
      dibujarMapaClusters(estadoServidor.mapa_clusters, ultimoPuntoUsuario);
    }
    if (btn.dataset.tab === "rl" && estadoServidor) {
      dibujarPanelRL(estadoServidor.rl);
    }
    if (btn.dataset.tab === "ingenieria" && estadoServidor) {
      dibujarPanelIngenieria(estadoServidor.metricas_cnn);
    }
  });
});

// --- Utilidad para leer errores HTTP ---
async function leerErrorHttp(res) {
  try {
    const body = await res.json();
    return body.detail || JSON.stringify(body);
  } catch {
    return await res.text();
  }
}

// --- Cargar estado inicial desde FastAPI ---
async function cargarEstado() {
  try {
    const res = await fetch("/api/estado");
    if (!res.ok) throw new Error(await leerErrorHttp(res));
    estadoServidor = await res.json();
    sincronizarComandosUI(estadoServidor.comandos, estadoServidor.comandos_entrenados);
    actualizarConteoDataset(estadoServidor.conteo_dataset);
    dibujarMapaClusters(estadoServidor.mapa_clusters, ultimoPuntoUsuario);
    dibujarPanelRL(estadoServidor.rl);
    dibujarPanelIngenieria(estadoServidor.metricas_cnn);
  } catch (err) {
    console.error("Error conectando con el backend:", err);
  }
}

function sincronizarComandosUI(todos, entrenados) {
  const activos = (entrenados && entrenados.length > 0) ? entrenados : (todos || []);
  document.getElementById("totalComandosActivos").textContent = activos.length;
  document.getElementById("listaComandosActivos").innerHTML = activos
    .map((cmd) => `<span class="cmd-tag">${cmd}</span>`)
    .join("");

  const select = document.getElementById("selectComando");
  const valorPrevio = select.value;
  select.innerHTML = (todos || [])
    .map((cmd) => `<option value="${cmd}">${cmd}</option>`)
    .join("");
  if (valorPrevio && todos.includes(valorPrevio)) {
    select.value = valorPrevio;
  }
}

// --- Grabación WAV PCM 16-bit nativa ---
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
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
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
      ctx.fillStyle = "#070d19";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      return;
    }
    requestAnimationFrame(frame);
    analyser.getByteTimeDomainData(dataArray);

    ctx.fillStyle = "#070d19";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#60a5fa";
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

function actualizarReproductor(blobWav) {
  const player = document.getElementById("audioPreview");
  if (ultimaUrlAudio) URL.revokeObjectURL(ultimaUrlAudio);
  ultimaUrlAudio = URL.createObjectURL(blobWav);
  player.src = ultimaUrlAudio;
  player.classList.remove("hidden");
}

// --- Enviar audio para inferencia (3 modelos) ---
async function enviarParaPrediccion(blobWav, nombre = "grabacion.wav") {
  const estado = document.getElementById("estadoGrabacion");
  estado.textContent = "Procesando señal con los 3 modelos...";
  actualizarReproductor(blobWav);

  const formData = new FormData();
  formData.append("archivo", blobWav, nombre);

  try {
    const res = await fetch("/api/predecir", { method: "POST", body: formData });
    if (!res.ok) throw new Error(await leerErrorHttp(res));
    const data = await res.json();
    ultimaPrediccion = data;
    mostrarResultados(data);
    estado.textContent = data.silencio_detectado
      ? "Señal demasiado débil o silencio. Hable más cerca del micrófono."
      : "Análisis completado.";
  } catch (err) {
    estado.textContent = "Error al analizar: " + err.message;
  }
}

function renderizarProbabilidades() {
  const contBarras = document.getElementById("barrasProbabilidad");
  const btnToggle = document.getElementById("btnToggleProbs");

  if (!ultimasProbabilidades || ultimasProbabilidades.length === 0) {
    btnToggle.classList.add("hidden");
    contBarras.innerHTML = `<p class="muted">Sin clasificación supervisada (no se detectó señal vocal).</p>`;
    return;
  }

  const limite = 6;
  const visibles = mostrarTodasProbs ? ultimasProbabilidades : ultimasProbabilidades.slice(0, limite);

  if (ultimasProbabilidades.length > limite) {
    btnToggle.classList.remove("hidden");
    btnToggle.textContent = mostrarTodasProbs
      ? "Mostrar Top 6"
      : `Mostrar los ${ultimasProbabilidades.length} comandos`;
  } else {
    btnToggle.classList.add("hidden");
  }

  contBarras.innerHTML = visibles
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
}

document.getElementById("btnToggleProbs").addEventListener("click", () => {
  mostrarTodasProbs = !mostrarTodasProbs;
  renderizarProbabilidades();
});

function claseAccionRL(accion) {
  if (accion === "ACEPTAR") return "act-aceptar";
  if (accion === "CONFIRMAR") return "act-confirmar";
  return "act-rechazar";
}

function mostrarResultados(data) {
  const { cnn, clustering, rl, espectrograma_b64, silencio_detectado, latencia_ms } = data;

  document.getElementById("comandoDetectado").textContent = cnn.comando;
  document.getElementById("confianzaValor").textContent = `${(cnn.confianza * 100).toFixed(1)}%`;

  const latEl = document.getElementById("latenciaValor");
  if (latencia_ms != null) {
    latEl.textContent = `Latencia: ${latencia_ms} ms`;
    latEl.classList.remove("hidden");
  }

  // Modelo 2: Clustering / DBSCAN
  const banner = document.getElementById("alertaRuido");
  banner.classList.remove("hidden", "ok", "warn");
  if (silencio_detectado) {
    banner.classList.add("warn");
    banner.textContent = "Modelo 2 (VAD/DBSCAN): Silencio o señal por debajo del umbral acústico.";
  } else if (clustering.es_outlier_ruido) {
    banner.classList.add("warn");
    banner.textContent = `Modelo 2 (DBSCAN): Posible ruido u outlier detectado · Cluster k-Means #${clustering.cluster_kmeans} (dist = ${clustering.distancia_centroide}).`;
  } else {
    banner.classList.add("ok");
    banner.textContent = `Modelo 2 (k-Means / DBSCAN): Señal acústica consistente · Cluster #${clustering.cluster_kmeans} (dist = ${clustering.distancia_centroide}).`;
  }

  // Modelo 3: Agente RL (Q-Learning)
  const panelRL = document.getElementById("panelDecisionRL");
  if (rl) {
    panelRL.classList.remove("hidden");
    const badge = document.getElementById("rlAccionBadge");
    badge.textContent = rl.accion;
    badge.className = `rl-action-badge ${claseAccionRL(rl.accion)}`;
    document.getElementById("rlAccionDesc").textContent = rl.accion_descripcion;
    document.getElementById("rlEstadoTexto").textContent =
      `Estado MDP: ${rl.estado_legible} · Q(ACEPTAR)=${rl.q_valores.ACEPTAR}, Q(CONFIRMAR)=${rl.q_valores.CONFIRMAR}, Q(RECHAZAR)=${rl.q_valores.RECHAZAR}`;
    document.getElementById("rlFeedbackMsg").textContent = "";
    document.getElementById("btnRlCorrecto").disabled = false;
    document.getElementById("btnRlError").disabled = false;
  }

  ultimasProbabilidades = cnn.probabilidades || [];
  renderizarProbabilidades();

  document.getElementById("contenedorSpec").innerHTML = `<img src="data:image/png;base64,${espectrograma_b64}" alt="Espectrograma Mel" />`;

  if (!silencio_detectado) {
    ultimoPuntoUsuario = clustering;
    if (estadoServidor) {
      dibujarMapaClusters(estadoServidor.mapa_clusters, ultimoPuntoUsuario);
    }
  }
}

// --- Feedback en vivo para el Agente RL ---
async function enviarFeedbackRL(fueCorrecto) {
  if (!ultimaPrediccion || !ultimaPrediccion.rl) return;
  const btnOk = document.getElementById("btnRlCorrecto");
  const btnErr = document.getElementById("btnRlError");
  const msg = document.getElementById("rlFeedbackMsg");
  btnOk.disabled = true;
  btnErr.disabled = true;

  try {
    const formData = new FormData();
    formData.append("estado", ultimaPrediccion.rl.estado);
    formData.append("accion", ultimaPrediccion.rl.accion);
    formData.append("fue_correcto", fueCorrecto ? "true" : "false");
    formData.append("era_ruido", (!fueCorrecto && ultimaPrediccion.clustering.es_outlier_ruido) ? "true" : "false");
    formData.append("comando", ultimaPrediccion.cnn.comando || "");

    const res = await fetch("/api/rl/feedback", { method: "POST", body: formData });
    if (!res.ok) throw new Error(await leerErrorHttp(res));
    const data = await res.json();
    const reg = data.registro;
    msg.textContent = `Q-Learning actualizado: r = ${reg.recompensa > 0 ? "+" : ""}${reg.recompensa} · Q(${reg.estado}, ${reg.accion}): ${reg.q_antes} → ${reg.q_despues}`;
    if (estadoServidor) {
      estadoServidor.rl = data.rl;
      dibujarPanelRL(data.rl);
    }
  } catch (err) {
    msg.textContent = "Error al actualizar Q-Learning: " + err.message;
    btnOk.disabled = false;
    btnErr.disabled = false;
  }
}

document.getElementById("btnRlCorrecto").addEventListener("click", () => enviarFeedbackRL(true));
document.getElementById("btnRlError").addEventListener("click", () => enviarFeedbackRL(false));

// --- Entrenar / Simular Q-Learning desde Pestaña 3 ---
document.getElementById("btnEntrenarRL").addEventListener("click", async () => {
  const btn = document.getElementById("btnEntrenarRL");
  const estado = document.getElementById("estadoEntrenamientoRL");
  btn.disabled = true;
  estado.textContent = "Ejecutando episodios de Q-Learning...";

  try {
    const formData = new FormData();
    formData.append("estrategia", document.getElementById("rlEstrategia").value);
    formData.append("alpha", document.getElementById("rlAlpha").value);
    formData.append("gamma", document.getElementById("rlGamma").value);
    formData.append("epsilon", document.getElementById("rlEpsilon").value);
    formData.append("n_episodios", document.getElementById("rlEpisodios").value);
    formData.append("reiniciar", "true");

    const res = await fetch("/api/rl/entrenar", { method: "POST", body: formData });
    if (!res.ok) throw new Error(await leerErrorHttp(res));
    const data = await res.json();
    estado.textContent = data.mensaje;
    if (estadoServidor) {
      estadoServidor.rl = data.rl;
    }
    dibujarPanelRL(data.rl);
  } catch (err) {
    estado.textContent = "Error entrenando RL: " + err.message;
  } finally {
    btn.disabled = false;
  }
});

// --- Eventos de grabación y carga de archivo ---
const btnGrabar = document.getElementById("btnGrabar");
btnGrabar.addEventListener("click", async () => {
  try {
    btnGrabar.classList.add("recording");
    btnGrabar.disabled = true;
    document.getElementById("estadoGrabacion").textContent = "Grabando señal de voz (1.5 s)...";
    const wavBlob = await grabarAudioWav(1500, true);
    btnGrabar.classList.remove("recording");
    btnGrabar.disabled = false;
    await enviarParaPrediccion(wavBlob);
  } catch {
    btnGrabar.classList.remove("recording");
    btnGrabar.disabled = false;
    document.getElementById("estadoGrabacion").textContent = "Habilite el permiso de micrófono en el navegador.";
  }
});

document.getElementById("inputWav").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  document.getElementById("nombreArchivo").textContent = file.name;
  await enviarParaPrediccion(file, file.name);
  e.target.value = "";
});

// --- Crear nuevo comando ---
document.getElementById("btnCrearComando").addEventListener("click", async () => {
  const input = document.getElementById("inputNuevoComando");
  const btn = document.getElementById("btnCrearComando");
  const estado = document.getElementById("estadoDataset");
  const nombre = input.value.trim();
  if (!nombre) {
    estado.textContent = "Ingrese el nombre del nuevo comando (ej. 'volumen').";
    return;
  }

  btn.disabled = true;
  try {
    const formData = new FormData();
    formData.append("nombre", nombre);
    const res = await fetch("/api/comandos/crear", { method: "POST", body: formData });
    if (!res.ok) throw new Error(await leerErrorHttp(res));
    const data = await res.json();
    input.value = "";
    estado.textContent = data.mensaje;
    await cargarEstado();
    document.getElementById("selectComando").value = data.comando;
  } catch (err) {
    estado.textContent = "Error: " + err.message;
  } finally {
    btn.disabled = false;
  }
});

// --- Crear 4 comandos sugeridos fáciles de reconocer (para llegar a 20) ---
document.getElementById("btnSugeridos").addEventListener("click", async () => {
  const sugeridos = ["volumen", "silencio", "menu", "aceptar"];
  const btn = document.getElementById("btnSugeridos");
  const estado = document.getElementById("estadoDataset");
  btn.disabled = true;
  const creados = [];
  try {
    for (const cmd of sugeridos) {
      const formData = new FormData();
      formData.append("nombre", cmd);
      const res = await fetch("/api/comandos/crear", { method: "POST", body: formData });
      if (res.ok) creados.push(cmd);
    }
    await cargarEstado();
    if (creados.length > 0) {
      estado.textContent = `Comandos creados: ${creados.join(", ")}. Grabe 6-8 muestras reales de cada uno y presione "Reentrenar los 3 Modelos".`;
      document.getElementById("selectComando").value = creados[0];
    } else {
      estado.textContent = "Los 4 comandos sugeridos (volumen, silencio, menu, aceptar) ya existen en el vocabulario.";
    }
  } catch (err) {
    estado.textContent = "Error al crear comandos sugeridos: " + err.message;
  } finally {
    btn.disabled = false;
  }
});

// --- Grabar muestra para el Dataset y Reentrenar ---
document.getElementById("btnGrabarDataset").addEventListener("click", async () => {
  const cmd = document.getElementById("selectComando").value;
  const btn = document.getElementById("btnGrabarDataset");
  const estado = document.getElementById("estadoDataset");
  if (!cmd) return;

  btn.disabled = true;
  estado.textContent = `Capturando muestra real para "${cmd}" (1.5 s)...`;
  try {
    const wavBlob = await grabarAudioWav(1500, false);
    const formData = new FormData();
    formData.append("comando", cmd);
    formData.append("archivo", wavBlob, `${cmd}.wav`);
    const res = await fetch("/api/dataset/guardar", { method: "POST", body: formData });
    if (!res.ok) throw new Error(await leerErrorHttp(res));
    const data = await res.json();
    estado.textContent = `${data.mensaje} (Total en clase: ${data.total_clase})`;
    await cargarEstado();
  } catch (err) {
    estado.textContent = "Error al grabar muestra: " + err.message;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("btnReentrenar").addEventListener("click", async () => {
  const btn = document.getElementById("btnReentrenar");
  const estado = document.getElementById("estadoEntrenamiento");
  btn.disabled = true;
  estado.textContent = "Entrenando los 3 modelos (Supervisado, Clustering y RL)...";
  try {
    const res = await fetch("/api/reentrenar", { method: "POST" });
    if (!res.ok) throw new Error(await leerErrorHttp(res));
    const data = await res.json();
    const acc = (data.metricas_cnn.accuracy_validacion * 100).toFixed(2);
    const f1 = data.metricas_cnn.f1_macro ? ` · Macro F1: ${(data.metricas_cnn.f1_macro * 100).toFixed(2)}%` : "";
    estado.textContent = `Reentrenamiento completado · Exactitud: ${acc}%${f1}`;
    await cargarEstado();
  } catch (err) {
    estado.textContent = "Error al reentrenar: " + err.message;
  } finally {
    btn.disabled = false;
  }
});

function actualizarConteoDataset(conteo) {
  const cont = document.getElementById("conteoClases");
  cont.innerHTML = Object.entries(conteo || {})
    .map(([cmd, n]) => {
      const clase = n < 5 ? "chip chip-low" : "chip";
      return `<div class="${clase}"><span>${cmd}</span><strong>${n}</strong></div>`;
    })
    .join("");
}

// --- Gráficos Plotly: Pestaña 2 (Clustering) ---
function dibujarMapaClusters(mapa, puntoUsuario) {
  if (!mapa || !mapa.puntos) return;
  document.getElementById("kpiClustersK").textContent = mapa.k ?? "—";
  document.getElementById("kpiSilhouette").textContent = mapa.silhouette_score;
  document.getElementById("kpiDbscanEps").textContent = mapa.dbscan_eps ?? "—";
  document.getElementById("kpiOutliers").textContent = mapa.dbscan_outliers_detectados;

  const porCluster = {};
  mapa.puntos.forEach((p) => {
    const key = `Cluster ${p.cluster_kmeans}`;
    if (!porCluster[key]) porCluster[key] = { x: [], y: [], text: [] };
    porCluster[key].x.push(p.x);
    porCluster[key].y.push(p.y);
    porCluster[key].text.push(`Comando real: ${p.comando_real}<br>Outlier DBSCAN: ${p.es_outlier_dbscan ? "Sí" : "No"}`);
  });

  const traces = Object.entries(porCluster).map(([nombre, d]) => ({
    x: d.x, y: d.y, text: d.text,
    mode: "markers", type: "scatter", name: nombre,
    marker: { size: 8, opacity: 0.85 }
  }));

  if (mapa.centroides_2d) {
    traces.push({
      x: mapa.centroides_2d.map((c) => c.x),
      y: mapa.centroides_2d.map((c) => c.y),
      mode: "markers", type: "scatter", name: "Centroides k-Means",
      marker: { symbol: "x", size: 12, color: "#ffffff", line: { width: 2 } }
    });
  }

  if (puntoUsuario) {
    traces.push({
      x: [puntoUsuario.x],
      y: [puntoUsuario.y],
      mode: "markers", type: "scatter", name: "Última grabación",
      marker: { symbol: "star", size: 18, color: "#f59e0b", line: { color: "#000", width: 1.5 } }
    });
  }

  Plotly.newPlot("plotClusters", traces, {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#070d19",
    font: { color: "#cbd5e1" },
    margin: { t: 20, l: 48, r: 20, b: 42 },
    xaxis: { title: "Componente Principal 1 (PCA)", gridcolor: "#172542" },
    yaxis: { title: "Componente Principal 2 (PCA)", gridcolor: "#172542" }
  }, { responsive: true });

  const contDendro = document.getElementById("contenedorDendrograma");
  if (contDendro && mapa.dendrograma_b64) {
    contDendro.innerHTML = `<img src="data:image/png;base64,${mapa.dendrograma_b64}" alt="Dendrograma Jerárquico" />`;
  }
}

// --- Gráficos Plotly: Pestaña 3 (Aprendizaje por Refuerzo) ---
function dibujarPanelRL(rl) {
  if (!rl) return;
  document.getElementById("kpiRlEpisodios").textContent = rl.episodios_entrenados;
  document.getElementById("kpiRlInteracciones").textContent = rl.interacciones_vivo;
  document.getElementById("kpiRlRecompensa").textContent =
    rl.recompensa_acumulada_vivo > 0 ? `+${rl.recompensa_acumulada_vivo}` : `${rl.recompensa_acumulada_vivo}`;
  document.getElementById("kpiRlEstrategia").textContent =
    rl.estrategia === "softmax" ? "Softmax (τ)" : `ε-greedy (${rl.epsilon})`;

  document.getElementById("rlEstrategia").value = rl.estrategia || "epsilon_greedy";
  document.getElementById("rlAlpha").value = rl.alpha;
  document.getElementById("rlGamma").value = rl.gamma;
  document.getElementById("rlEpsilon").value = rl.epsilon;

  // 1. Heatmap Tabla Q(s, a)
  Plotly.newPlot("plotQTable", [{
    z: rl.matriz_q,
    x: rl.acciones,
    y: rl.estados,
    type: "heatmap",
    colorscale: "YlGnBu",
    text: rl.matriz_q.map((fila) => fila.map((v) => v.toFixed(1))),
    texttemplate: "%{text}",
    hovertemplate: "Estado: %{y}<br>Acción: %{x}<br>Q(s,a): %{z:.2f}<extra></extra>"
  }], {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#070d19",
    font: { color: "#cbd5e1" },
    margin: { t: 16, l: 115, r: 20, b: 42 },
    xaxis: { title: "Acción (A)" },
    yaxis: { autorange: "reversed" }
  }, { responsive: true });

  // 2. Curva de recompensa media por episodio
  const curva = rl.curva_recompensa || [];
  Plotly.newPlot("plotCurvaRL", [{
    x: curva.map((p) => p.episodio),
    y: curva.map((p) => p.recompensa_media),
    mode: "lines+markers",
    name: "Recompensa media",
    line: { color: "#f59e0b", width: 2.5 },
    marker: { size: 5 }
  }], {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#070d19",
    font: { color: "#cbd5e1" },
    margin: { t: 18, l: 50, r: 16, b: 40 },
    xaxis: { title: "Episodio", gridcolor: "#172542" },
    yaxis: { title: "Recompensa media", gridcolor: "#172542" }
  }, { responsive: true });

  // 3. Tabla de política óptima + función de valor V*(s)
  const tbodyPol = document.getElementById("tablaPoliticaRL");
  tbodyPol.innerHTML = (rl.estados || []).map((s) => {
    const q = rl.q_table[s] || {};
    const opt = rl.politica_optima[s];
    const vStar = Math.max(q.ACEPTAR ?? 0, q.CONFIRMAR ?? 0, q.RECHAZAR ?? 0);
    return `
      <tr>
        <td><strong>${s}</strong></td>
        <td><span class="rl-action-badge ${claseAccionRL(opt)}">${opt}</span></td>
        <td><strong>${vStar.toFixed(2)}</strong></td>
        <td>${(q.ACEPTAR ?? 0).toFixed(2)}</td>
        <td>${(q.CONFIRMAR ?? 0).toFixed(2)}</td>
        <td>${(q.RECHAZAR ?? 0).toFixed(2)}</td>
      </tr>`;
  }).join("");

  // 4. Registro de recompensas en vivo
  const tbodyHist = document.getElementById("tablaHistorialRL");
  const hist = rl.historial_vivo || [];
  if (hist.length === 0) {
    tbodyHist.innerHTML = `<tr><td colspan="5" class="muted">Aún no hay retroalimentación en vivo. Evalúe una predicción en la Pestaña 1.</td></tr>`;
  } else {
    tbodyHist.innerHTML = hist.map((h) => `
      <tr>
        <td>${h.timestamp}</td>
        <td><strong>${h.comando || "—"}</strong></td>
        <td>${h.estado} · ${h.accion}</td>
        <td class="${h.recompensa >= 0 ? "rew-pos" : "rew-neg"}">${h.recompensa > 0 ? "+" : ""}${h.recompensa}</td>
        <td>${h.q_antes} → <strong>${h.q_despues}</strong></td>
      </tr>`).join("");
  }
}

// --- Gráficos Plotly: Pestaña 4 (Ingeniería y Validación) ---
function dibujarPanelIngenieria(metricas) {
  if (!metricas) return;
  document.getElementById("infoTipoModelo").textContent = `Arquitectura activa: ${metricas.tipo_modelo}`;
  document.getElementById("kpiAccuracy").textContent = `${(metricas.accuracy_validacion * 100).toFixed(2)}%`;
  document.getElementById("kpiMacroPrec").textContent =
    metricas.precision_macro != null ? `${(metricas.precision_macro * 100).toFixed(2)}%` : "—";
  document.getElementById("kpiMacroRec").textContent =
    metricas.recall_macro != null ? `${(metricas.recall_macro * 100).toFixed(2)}%` : "—";
  document.getElementById("kpiMacroF1").textContent =
    metricas.f1_macro != null ? `${(metricas.f1_macro * 100).toFixed(2)}%` : "—";

  const h = metricas.historial || {};
  const epochs = (h.accuracy || []).map((_, i) => i + 1);
  Plotly.newPlot("plotCurvas", [
    { x: epochs, y: h.accuracy || [], mode: "lines+markers", name: "Entrenamiento", line: { color: "#60a5fa" } },
    { x: epochs, y: h.val_accuracy || [], mode: "lines+markers", name: "Validación", line: { color: "#10b981" } }
  ], {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#070d19",
    font: { color: "#cbd5e1" },
    margin: { t: 25, l: 45, r: 15, b: 35 },
    title: { text: "Precisión Real por Época (Train vs Validación)", font: { size: 13 } },
    xaxis: { title: "Época", gridcolor: "#172542" },
    yaxis: { title: "Accuracy", range: [0, 1.05], gridcolor: "#172542" }
  }, { responsive: true });

  Plotly.newPlot("plotConfusion", [{
    z: metricas.matriz_confusion,
    x: metricas.clases,
    y: metricas.clases,
    type: "heatmap",
    colorscale: "Blues",
    hovertemplate: "Real: %{y}<br>Predicho: %{x}<br>Muestras: %{z}<extra></extra>"
  }], {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#070d19",
    font: { color: "#cbd5e1" },
    margin: { t: 20, l: 88, r: 20, b: 75 },
    xaxis: { title: "Predicción del Modelo", tickangle: -35 },
    yaxis: { title: "Comando Real", autorange: "reversed" }
  }, { responsive: true });

  const tbody = document.getElementById("tablaMetricasBody");
  const filas = metricas.metricas_por_clase || [];
  if (filas.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted">Reentrene para generar el desglose por comando.</td></tr>`;
    return;
  }
  tbody.innerHTML = filas
    .map((m) => `
      <tr>
        <td><strong>${m.comando}</strong></td>
        <td>${(m.precision * 100).toFixed(1)}%</td>
        <td>${(m.recall * 100).toFixed(1)}%</td>
        <td><strong>${(m.f1 * 100).toFixed(1)}%</strong></td>
        <td>${m.soporte}</td>
      </tr>`)
    .join("");
}

// Iniciar
cargarEstado();
