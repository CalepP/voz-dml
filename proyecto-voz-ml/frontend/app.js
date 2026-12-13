/* ============================================================================
   VozML ES — Controlador de interfaz azul orientada a gráficos y estadísticas
   ============================================================================ */
(function () {
  "use strict";

  let estadoServidor = null;
  let ultimoPuntoUsuario = null;
  let ultimaPrediccion = null;
  let ultimasProbabilidades = [];
  let mostrarTodasProbs = false;
  let ultimaUrlAudio = null;

  const BLUE = {
    plotBg: "#060e1f",
    grid: "rgba(56, 189, 248, 0.12)",
    text: "#bfd4ec",
    cyan: "#38bdf8",
    ice: "#7dd3fc",
    cobalt: "#3b82f6",
    indigo: "#818cf8",
    teal: "#14b8a6",
    ok: "#10b981",
    bad: "#f43f5e",
    series: [
      "#38bdf8", "#3b82f6", "#818cf8", "#22d3ee",
      "#14b8a6", "#60a5fa", "#a5b4fc", "#0ea5e9",
      "#2dd4bf", "#6366f1", "#7dd3fc", "#2563eb",
      "#34d399", "#93c5fd", "#06b6d4", "#4f46e5"
    ]
  };
  const CFG = { responsive: true, displayModeBar: false };

  function $(id) { return document.getElementById(id); }

  /* --------------------------------------------------------------------------
     Navegación por pestañas
     -------------------------------------------------------------------------- */
  document.querySelectorAll(".tab-btn[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const panel = $(`tab-${target}`);
      if (panel) panel.classList.add("active");

      requestAnimationFrame(() => {
        if (!estadoServidor) return;
        if (target === "vivo") dibujarGraficoLiveProbs(ultimasProbabilidades);
        if (target === "clusters") dibujarPanelClusters(estadoServidor.mapa_clusters, ultimoPuntoUsuario);
        if (target === "rl") dibujarPanelRL(estadoServidor.rl);
        if (target === "estadisticas") dibujarPanelEstadisticas(estadoServidor.metricas_cnn);
      });
    });
  });

  async function leerErrorHttp(res) {
    try {
      const body = await res.json();
      return body.detail || JSON.stringify(body);
    } catch {
      return await res.text();
    }
  }

  /* --------------------------------------------------------------------------
     Carga inicial desde FastAPI
     -------------------------------------------------------------------------- */
  async function cargarEstado() {
    try {
      const res = await fetch("/api/estado");
      if (!res.ok) throw new Error(await leerErrorHttp(res));
      estadoServidor = await res.json();
      sincronizarComandosUI(estadoServidor.comandos, estadoServidor.comandos_entrenados);
      actualizarConteoDataset(estadoServidor.conteo_dataset);
      actualizarHeroMetricas(estadoServidor.metricas_cnn);
      dibujarGraficoLiveProbs(ultimasProbabilidades);
      dibujarPanelClusters(estadoServidor.mapa_clusters, ultimoPuntoUsuario);
      dibujarPanelRL(estadoServidor.rl);
      dibujarPanelEstadisticas(estadoServidor.metricas_cnn);
    } catch (err) {
      console.error("Error conectando con el backend:", err);
      if ($("estadoGrabacion")) $("estadoGrabacion").textContent = "Sin conexión con el servidor local.";
    }
  }

  function actualizarHeroMetricas(m) {
    if (!m) return;
    if ($("heroAcc")) $("heroAcc").textContent = `${(m.accuracy_validacion * 100).toFixed(1).replace(".", ",")} %`;
    if ($("heroF1") && m.f1_macro != null) {
      $("heroF1").textContent = `${(m.f1_macro * 100).toFixed(1).replace(".", ",")} %`;
    }
  }

  function sincronizarComandosUI(todos, entrenados) {
    const lista = todos || [];
    const setEnt = new Set(entrenados || []);
    if ($("totalComandosActivos")) $("totalComandosActivos").textContent = String(lista.length);
    if ($("badgeEntrenados")) $("badgeEntrenados").textContent = `${setEnt.size} activos / ${lista.length}`;

    if ($("listaComandosActivos")) {
      $("listaComandosActivos").innerHTML = lista.map((cmd) => {
        const ok = setEnt.has(cmd);
        return `<span class="${ok ? "trained" : "pending"}" title="${ok ? "Entrenado y activo" : "Sin grabaciones aún: graba en Estadísticas y Dataset"}">${cmd}</span>`;
      }).join("");
    }

    const sel = $("selectComando");
    if (sel) {
      const prev = sel.value;
      sel.innerHTML = lista.map((cmd) => `<option value="${cmd}">${cmd}</option>`).join("");
      if (prev && lista.includes(prev)) sel.value = prev;
    }
  }

  /* --------------------------------------------------------------------------
     Grabación WAV PCM 16-bit
     -------------------------------------------------------------------------- */
  async function grabarAudioWav(duracionMs = 2000, animarCanvas = true) {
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
    if (animarCanvas) dibujarOndaEnVivo(analyser, () => animando);

    await new Promise((resolve) => setTimeout(resolve, duracionMs));
    animando = false;

    processor.disconnect();
    analyser.disconnect();
    source.disconnect();
    stream.getTracks().forEach((t) => t.stop());

    const sr = audioCtx.sampleRate;
    await audioCtx.close();

    const totalLen = chunks.reduce((acc, a) => acc + a.length, 0);
    const samples = new Float32Array(totalLen);
    let off = 0;
    for (const a of chunks) { samples.set(a, off); off += a.length; }
    return codificarWavPCM(samples, sr);
  }

  function codificarWavPCM(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const ws = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
    ws(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    ws(8, "WAVE");
    ws(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    ws(36, "data");
    view.setUint32(40, samples.length * 2, true);
    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([view], { type: "audio/wav" });
  }

  function limpiarOnda() {
    const canvas = $("waveCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#060d1c";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
    ctx.beginPath();
    ctx.moveTo(0, canvas.height / 2);
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
  }

  function dibujarOndaEnVivo(analyser, seguir) {
    const canvas = $("waveCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const data = new Uint8Array(analyser.fftSize);

    function frame() {
      if (!seguir()) { limpiarOnda(); return; }
      requestAnimationFrame(frame);
      analyser.getByteTimeDomainData(data);

      ctx.fillStyle = "#060d1c";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.lineWidth = 2;
      ctx.strokeStyle = BLUE.cyan;
      ctx.beginPath();
      const slice = canvas.width / data.length;
      let x = 0;
      for (let i = 0; i < data.length; i++) {
        const y = (data[i] / 128.0) * (canvas.height / 2);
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
    const player = $("audioPreview");
    if (!player) return;
    if (ultimaUrlAudio) URL.revokeObjectURL(ultimaUrlAudio);
    ultimaUrlAudio = URL.createObjectURL(blobWav);
    player.src = ultimaUrlAudio;
    player.classList.remove("hidden");
  }

  /* --------------------------------------------------------------------------
     Predicción en vivo
     -------------------------------------------------------------------------- */
  async function enviarParaPrediccion(blobWav, nombre = "grabacion.wav") {
    const est = $("estadoGrabacion");
    est.textContent = "Analizando con los 3 modelos…";
    actualizarReproductor(blobWav);

    const fd = new FormData();
    fd.append("archivo", blobWav, nombre);
    try {
      const res = await fetch("/api/predecir", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await leerErrorHttp(res));
      const data = await res.json();
      ultimaPrediccion = data;
      mostrarResultados(data);
      est.textContent = data.silencio_detectado
        ? "Señal muy débil o silencio. Habla más cerca del micrófono."
        : "Análisis completado.";
    } catch (err) {
      est.textContent = "Error: " + err.message;
    }
  }

  function renderizarProbabilidades() {
    const cont = $("barrasProbabilidad");
    const btn = $("btnToggleProbs");
    if (!cont || !btn) return;
    if (!ultimasProbabilidades || ultimasProbabilidades.length === 0) {
      btn.classList.add("hidden");
      cont.innerHTML = `<p class="muted">Sin clasificación vocal.</p>`;
      dibujarGraficoLiveProbs([]);
      return;
    }

    const lim = 6;
    const vis = mostrarTodasProbs ? ultimasProbabilidades : ultimasProbabilidades.slice(0, lim);
    if (ultimasProbabilidades.length > lim) {
      btn.classList.remove("hidden");
      btn.textContent = mostrarTodasProbs ? "Ver top 6" : `Ver todas (${ultimasProbabilidades.length})`;
    } else {
      btn.classList.add("hidden");
    }

    cont.innerHTML = vis.map((p) => `
      <div class="prob-item">
        <div class="prob-top">
          <span>${p.comando}</span>
          <span>${(p.probabilidad * 100).toFixed(1)} %</span>
        </div>
        <div class="prob-track"><div class="prob-fill" style="width:${(p.probabilidad * 100).toFixed(1)}%"></div></div>
      </div>`).join("");

    dibujarGraficoLiveProbs(ultimasProbabilidades);
  }

  function dibujarGraficoLiveProbs(probs) {
    if (!$("plotLiveProbs") || typeof Plotly === "undefined") return;
    const top = (probs && probs.length ? probs.slice(0, 8) : [
      { comando: "encender", probabilidad: 0 },
      { comando: "apagar", probabilidad: 0 },
      { comando: "arriba", probabilidad: 0 },
      { comando: "abajo", probabilidad: 0 },
      { comando: "si", probabilidad: 0 },
      { comando: "no", probabilidad: 0 }
    ]);
    Plotly.newPlot("plotLiveProbs", [{
      x: top.map((p) => p.comando.toUpperCase()),
      y: top.map((p) => Number((p.probabilidad * 100).toFixed(1))),
      type: "bar",
      marker: {
        color: top.map((_, i) => i === 0 ? BLUE.cyan : (i === 1 ? BLUE.cobalt : "rgba(99, 102, 241, 0.72)")),
        line: { color: "rgba(125, 211, 252, 0.5)", width: 1 }
      },
      text: top.map((p) => `${(p.probabilidad * 100).toFixed(1)}%`),
      textposition: "outside",
      textfont: { size: 10, color: BLUE.ice }
    }], {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: BLUE.plotBg,
      font: { color: BLUE.text, size: 11 },
      margin: { t: 18, l: 38, r: 10, b: 44 },
      xaxis: { tickangle: -20, gridcolor: BLUE.grid },
      yaxis: { range: [0, 112], ticksuffix: "%", gridcolor: BLUE.grid }
    }, CFG);
  }

  if ($("btnToggleProbs")) {
    $("btnToggleProbs").addEventListener("click", () => {
      mostrarTodasProbs = !mostrarTodasProbs;
      renderizarProbabilidades();
    });
  }

  function claseRL(accion) {
    if (accion === "ACEPTAR") return "aceptar";
    if (accion === "CONFIRMAR") return "confirmar";
    return "rechazar";
  }

  function mostrarResultados(data) {
    const { cnn, clustering, rl, espectrograma_b64, silencio_detectado, latencia_ms } = data;
    $("comandoDetectado").textContent = cnn.comando;
    $("confianzaValor").textContent = `${(cnn.confianza * 100).toFixed(1).replace(".", ",")} %`;
    if ($("latenciaValor") && latencia_ms != null) {
      $("latenciaValor").textContent = `${latencia_ms} ms`;
      $("latenciaValor").classList.remove("hidden");
    }

    const ban = $("alertaRuido");
    ban.classList.remove("hidden", "ok", "warn");
    if (silencio_detectado) {
      ban.classList.add("warn");
      ban.textContent = "VAD / DBSCAN: silencio o señal demasiado débil.";
    } else if (clustering.es_outlier_ruido) {
      ban.classList.add("warn");
      ban.textContent = `DBSCAN: posible ruido u outlier · Clúster #${clustering.cluster_kmeans} (dist. ${clustering.distancia_centroide}).`;
    } else {
      ban.classList.add("ok");
      ban.textContent = `k-Means / DBSCAN: señal consistente · Clúster #${clustering.cluster_kmeans} (dist. ${clustering.distancia_centroide}).`;
    }

    if (rl && $("panelDecisionRL")) {
      $("panelDecisionRL").classList.remove("hidden");
      const badge = $("rlAccionBadge");
      badge.textContent = rl.accion;
      badge.className = `rl-badge ${claseRL(rl.accion)}`;
      $("rlAccionDesc").textContent = rl.accion_descripcion;
      $("rlEstadoTexto").textContent =
        `Estado: ${rl.estado_legible} · ACEPTAR=${rl.q_valores.ACEPTAR}, CONFIRMAR=${rl.q_valores.CONFIRMAR}, RECHAZAR=${rl.q_valores.RECHAZAR}`;
      $("rlFeedbackMsg").textContent = "";
      $("btnRlCorrecto").disabled = false;
      $("btnRlError").disabled = false;
    }

    ultimasProbabilidades = cnn.probabilidades || [];
    renderizarProbabilidades();

    if ($("contenedorSpec") && espectrograma_b64) {
      $("contenedorSpec").innerHTML = `<img src="data:image/png;base64,${espectrograma_b64}" alt="Espectrograma Mel" />`;
    }

    if (!silencio_detectado) {
      ultimoPuntoUsuario = clustering;
      if (estadoServidor) dibujarPanelClusters(estadoServidor.mapa_clusters, ultimoPuntoUsuario);
    }
  }

  /* --------------------------------------------------------------------------
     Feedback RL + Entrenamiento RL
     -------------------------------------------------------------------------- */
  async function enviarFeedbackRL(fueCorrecto) {
    if (!ultimaPrediccion || !ultimaPrediccion.rl) return;
    $("btnRlCorrecto").disabled = true;
    $("btnRlError").disabled = true;
    const msg = $("rlFeedbackMsg");

    try {
      const fd = new FormData();
      fd.append("estado", ultimaPrediccion.rl.estado);
      fd.append("accion", ultimaPrediccion.rl.accion);
      fd.append("fue_correcto", fueCorrecto ? "true" : "false");
      fd.append("era_ruido", (!fueCorrecto && ultimaPrediccion.clustering.es_outlier_ruido) ? "true" : "false");
      fd.append("comando", ultimaPrediccion.cnn.comando || "");

      const res = await fetch("/api/rl/feedback", { method: "POST", body: fd });
      if (!res.ok) throw new Error(await leerErrorHttp(res));
      const data = await res.json();
      const reg = data.registro;
      msg.textContent = `Actualizado: recompensa ${reg.recompensa > 0 ? "+" : ""}${reg.recompensa} · ${reg.q_antes} → ${reg.q_despues}`;
      if (estadoServidor) {
        estadoServidor.rl = data.rl;
        dibujarPanelRL(data.rl);
      }
    } catch (err) {
      msg.textContent = "Error: " + err.message;
      $("btnRlCorrecto").disabled = false;
      $("btnRlError").disabled = false;
    }
  }

  if ($("btnRlCorrecto")) $("btnRlCorrecto").addEventListener("click", () => enviarFeedbackRL(true));
  if ($("btnRlError")) $("btnRlError").addEventListener("click", () => enviarFeedbackRL(false));

  if ($("btnEntrenarRL")) {
    $("btnEntrenarRL").addEventListener("click", async () => {
      const btn = $("btnEntrenarRL"), est = $("estadoEntrenamientoRL");
      btn.disabled = true;
      est.textContent = "Entrenando episodios…";
      try {
        const fd = new FormData();
        fd.append("estrategia", $("rlEstrategia").value);
        fd.append("alpha", $("rlAlpha").value);
        fd.append("gamma", $("rlGamma").value);
        fd.append("epsilon", $("rlEpsilon").value);
        fd.append("n_episodios", $("rlEpisodios").value);
        fd.append("reiniciar", "true");

        const res = await fetch("/api/rl/entrenar", { method: "POST", body: fd });
        if (!res.ok) throw new Error(await leerErrorHttp(res));
        const data = await res.json();
        est.textContent = data.mensaje;
        if (estadoServidor) estadoServidor.rl = data.rl;
        dibujarPanelRL(data.rl);
      } catch (err) {
        est.textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
      }
    });
  }

  /* --------------------------------------------------------------------------
     Eventos micrófono, WAV y gestión del dataset
     -------------------------------------------------------------------------- */
  if ($("btnGrabar")) {
    $("btnGrabar").addEventListener("click", async () => {
      const btn = $("btnGrabar");
      try {
        btn.classList.add("rec");
        btn.disabled = true;
        $("estadoGrabacion").textContent = "Grabando voz (2,0 s)…";
        const wav = await grabarAudioWav(2000, true);
        btn.classList.remove("rec");
        btn.disabled = false;
        await enviarParaPrediccion(wav);
      } catch {
        btn.classList.remove("rec");
        btn.disabled = false;
        $("estadoGrabacion").textContent = "Habilita el permiso de micrófono en el navegador.";
      }
    });
  }

  if ($("inputWav")) {
    $("inputWav").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      if ($("nombreArchivo")) $("nombreArchivo").textContent = file.name;
      await enviarParaPrediccion(file, file.name);
      e.target.value = "";
    });
  }

  if ($("btnCrearComando")) {
    $("btnCrearComando").addEventListener("click", async () => {
      const input = $("inputNuevoComando"), btn = $("btnCrearComando"), est = $("estadoDataset");
      const nombre = input.value.trim();
      if (!nombre) { est.textContent = "Ingresa el nombre del comando."; return; }
      btn.disabled = true;
      try {
        const fd = new FormData();
        fd.append("nombre", nombre);
        const res = await fetch("/api/comandos/crear", { method: "POST", body: fd });
        if (!res.ok) throw new Error(await leerErrorHttp(res));
        const data = await res.json();
        input.value = "";
        est.textContent = data.mensaje;
        await cargarEstado();
        if ($("selectComando")) $("selectComando").value = data.comando;
      } catch (err) {
        est.textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
      }
    });
  }

  if ($("btnGrabarDataset")) {
    $("btnGrabarDataset").addEventListener("click", async () => {
      const cmd = $("selectComando").value, btn = $("btnGrabarDataset"), est = $("estadoDataset");
      if (!cmd) return;
      btn.disabled = true;
      est.textContent = `Grabando muestra para «${cmd}» (2,0 s)…`;
      try {
        const wav = await grabarAudioWav(2000, false);
        const fd = new FormData();
        fd.append("comando", cmd);
        fd.append("archivo", wav, `${cmd}.wav`);
        const res = await fetch("/api/dataset/guardar", { method: "POST", body: fd });
        if (!res.ok) throw new Error(await leerErrorHttp(res));
        const data = await res.json();
        est.textContent = `${data.mensaje} (total: ${data.total_clase}).`;
        await cargarEstado();
      } catch (err) {
        est.textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
      }
    });
  }

  if ($("btnReentrenar")) {
    $("btnReentrenar").addEventListener("click", async () => {
      const btn = $("btnReentrenar"), est = $("estadoEntrenamiento");
      btn.disabled = true;
      est.textContent = "Reentrenando los 3 modelos…";
      try {
        const res = await fetch("/api/reentrenar", { method: "POST" });
        if (!res.ok) throw new Error(await leerErrorHttp(res));
        const data = await res.json();
        est.textContent = `Completado · Exactitud: ${(data.metricas_cnn.accuracy_validacion * 100).toFixed(2)} %`;
        await cargarEstado();
      } catch (err) {
        est.textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
      }
    });
  }

  function actualizarConteoDataset(conteo) {
    const total = Object.values(conteo || {}).reduce((a, n) => a + (Number(n) || 0), 0);
    if ($("heroAudios")) $("heroAudios").textContent = String(total);
    if ($("conteoClases")) {
      $("conteoClases").innerHTML = Object.entries(conteo || {}).map(([cmd, n]) =>
        `<div class="${n < 5 ? "low" : ""}"><span>${cmd}</span><b>${n}</b></div>`
      ).join("");
    }
  }

  /* --------------------------------------------------------------------------
     Pestaña 2: Gráficos Clustering
     -------------------------------------------------------------------------- */
  function dibujarPanelClusters(mapa, puntoUsuario) {
    if (!mapa || !mapa.puntos) return;
    if ($("kK")) $("kK").textContent = mapa.k ?? "—";
    if ($("kSil")) $("kSil").textContent = mapa.silhouette_score;
    if ($("kEps")) $("kEps").textContent = mapa.dbscan_eps ?? "—";
    if ($("kOut")) $("kOut").textContent = mapa.dbscan_outliers_detectados;

    if (typeof Plotly !== "undefined") {
      const porCluster = {};
      mapa.puntos.forEach((p) => {
        const k = p.cluster_kmeans;
        if (!porCluster[k]) porCluster[k] = { x: [], y: [], text: [], cmds: {} };
        porCluster[k].x.push(p.x);
        porCluster[k].y.push(p.y);
        porCluster[k].text.push(`Comando: ${p.comando_real}<br>Outlier DBSCAN: ${p.es_outlier_dbscan ? "Sí" : "No"}`);
        porCluster[k].cmds[p.comando_real] = (porCluster[k].cmds[p.comando_real] || 0) + 1;
      });

      const keys = Object.keys(porCluster).map(Number).sort((a, b) => a - b);
      const traces = keys.map((k, idx) => ({
        x: porCluster[k].x,
        y: porCluster[k].y,
        text: porCluster[k].text,
        mode: "markers",
        type: "scatter",
        name: `C${k}`,
        marker: { size: 7, opacity: 0.85, color: BLUE.series[idx % BLUE.series.length] }
      }));

      if (mapa.centroides_2d) {
        traces.push({
          x: mapa.centroides_2d.map((c) => c.x),
          y: mapa.centroides_2d.map((c) => c.y),
          mode: "markers", type: "scatter", name: "Centroides",
          marker: { symbol: "x", size: 11, color: "#ffffff", line: { width: 2 } }
        });
      }

      if (puntoUsuario) {
        traces.push({
          x: [puntoUsuario.x], y: [puntoUsuario.y],
          mode: "markers", type: "scatter", name: "Última voz",
          marker: { symbol: "star", size: 17, color: "#22d3ee", line: { color: "#ffffff", width: 1.5 } }
        });
      }

      if ($("plotClusters")) {
        Plotly.newPlot("plotClusters", traces, {
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: BLUE.plotBg,
          font: { color: BLUE.text, size: 11 },
          margin: { t: 16, l: 46, r: 14, b: 40 },
          legend: { font: { size: 10 } },
          xaxis: { title: "PCA 1", gridcolor: BLUE.grid },
          yaxis: { title: "PCA 2", gridcolor: BLUE.grid }
        }, CFG);
      }

      // Gráfico de barras de tamaño y pureza por clúster
      if ($("plotClusterBars")) {
        const sizes = keys.map((k) => porCluster[k].x.length);
        const purities = keys.map((k) => {
          const vals = Object.values(porCluster[k].cmds);
          const mx = Math.max(...vals);
          return Number(((mx / porCluster[k].x.length) * 100).toFixed(1));
        });
        const domCmds = keys.map((k) => {
          return Object.entries(porCluster[k].cmds).sort((a, b) => b[1] - a[1])[0][0];
        });

        Plotly.newPlot("plotClusterBars", [
          {
            x: keys.map((k) => `C${k}`),
            y: sizes,
            type: "bar",
            name: "Muestras",
            text: domCmds,
            hovertemplate: "Clúster %{x}<br>Muestras: %{y}<br>Dominante: %{text}<extra></extra>",
            marker: { color: BLUE.cobalt, line: { color: BLUE.cyan, width: 1 } }
          },
          {
            x: keys.map((k) => `C${k}`),
            y: purities,
            type: "scatter",
            mode: "lines+markers",
            name: "Pureza (%)",
            yaxis: "y2",
            line: { color: BLUE.cyan, width: 2.2 },
            marker: { size: 6, color: BLUE.ice }
          }
        ], {
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: BLUE.plotBg,
          font: { color: BLUE.text, size: 11 },
          margin: { t: 22, l: 44, r: 44, b: 38 },
          legend: { orientation: "h", y: 1.12, x: 0 },
          xaxis: { gridcolor: BLUE.grid },
          yaxis: { title: "Muestras", gridcolor: BLUE.grid },
          yaxis2: { title: "Pureza %", overlaying: "y", side: "right", range: [0, 105], showgrid: false }
        }, CFG);
      }
    }

    if ($("contenedorDendrograma") && mapa.dendrograma_b64) {
      $("contenedorDendrograma").innerHTML = `<img src="data:image/png;base64,${mapa.dendrograma_b64}" alt="Dendrograma Jerárquico" />`;
    }
  }

  /* --------------------------------------------------------------------------
     Pestaña 3: Gráficos Aprendizaje por Refuerzo
     -------------------------------------------------------------------------- */
  function dibujarPanelRL(rl) {
    if (!rl) return;
    if ($("kRlEp")) $("kRlEp").textContent = rl.episodios_entrenados;
    if ($("kRlLive")) $("kRlLive").textContent = rl.interacciones_vivo;
    if ($("kRlRew")) $("kRlRew").textContent = rl.recompensa_acumulada_vivo > 0 ? `+${rl.recompensa_acumulada_vivo}` : `${rl.recompensa_acumulada_vivo}`;
    if ($("kRlStr")) $("kRlStr").textContent = rl.estrategia === "softmax" ? "Softmax" : `ε-greedy (${rl.epsilon})`;

    if ($("rlEstrategia")) $("rlEstrategia").value = rl.estrategia || "epsilon_greedy";
    if ($("rlAlpha")) $("rlAlpha").value = rl.alpha;
    if ($("rlGamma")) $("rlGamma").value = rl.gamma;
    if ($("rlEpsilon")) $("rlEpsilon").value = rl.epsilon;

    if ($("plotQTable") && typeof Plotly !== "undefined") {
      Plotly.newPlot("plotQTable", [{
        z: rl.matriz_q,
        x: rl.acciones,
        y: rl.estados,
        type: "heatmap",
        colorscale: [[0, "#071329"], [0.35, "#1d4ed8"], [0.7, "#0ea5e9"], [1, "#7dd3fc"]],
        text: rl.matriz_q.map((f) => f.map((v) => v.toFixed(1))),
        texttemplate: "%{text}",
        textfont: { color: "#ffffff", size: 11 },
        hovertemplate: "Estado: %{y}<br>Acción: %{x}<br>Valor Q: %{z:.2f}<extra></extra>"
      }], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: BLUE.plotBg,
        font: { color: BLUE.text, size: 11 },
        margin: { t: 14, l: 112, r: 14, b: 36 },
        yaxis: { autorange: "reversed" }
      }, CFG);
    }

    if ($("plotCurvaRL") && typeof Plotly !== "undefined") {
      const curva = rl.curva_recompensa || [];
      Plotly.newPlot("plotCurvaRL", [{
        x: curva.map((p) => p.episodio),
        y: curva.map((p) => p.recompensa_media),
        mode: "lines+markers",
        fill: "tozeroy",
        fillcolor: "rgba(56, 189, 248, 0.14)",
        line: { color: BLUE.cyan, width: 2.3 },
        marker: { size: 4, color: BLUE.ice }
      }], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: BLUE.plotBg,
        font: { color: BLUE.text, size: 11 },
        margin: { t: 14, l: 46, r: 14, b: 36 },
        xaxis: { title: "Episodio", gridcolor: BLUE.grid },
        yaxis: { title: "Recompensa", gridcolor: BLUE.grid }
      }, CFG);
    }

    if ($("tablaPoliticaRL")) {
      $("tablaPoliticaRL").innerHTML = (rl.estados || []).map((s) => {
        const q = rl.q_table[s] || {};
        const opt = rl.politica_optima[s];
        const v = Math.max(q.ACEPTAR ?? 0, q.CONFIRMAR ?? 0, q.RECHAZAR ?? 0);
        return `
          <tr>
            <td>${s}</td>
            <td><span class="rl-badge ${claseRL(opt)}">${opt}</span></td>
            <td><b>${v.toFixed(2)}</b></td>
            <td>${(q.ACEPTAR ?? 0).toFixed(2)}</td>
            <td>${(q.CONFIRMAR ?? 0).toFixed(2)}</td>
            <td>${(q.RECHAZAR ?? 0).toFixed(2)}</td>
          </tr>`;
      }).join("");
    }

    if ($("tablaHistorialRL")) {
      const hist = rl.historial_vivo || [];
      $("tablaHistorialRL").innerHTML = hist.length === 0
        ? `<tr><td colspan="5" class="muted">Sin retroalimentación registrada aún.</td></tr>`
        : hist.map((h) => `
          <tr>
            <td>${h.timestamp}</td>
            <td>${h.comando || "—"}</td>
            <td>${h.estado} · ${h.accion}</td>
            <td class="${h.recompensa >= 0 ? "good" : "low"}">${h.recompensa > 0 ? "+" : ""}${h.recompensa}</td>
            <td>${h.q_antes} → <b>${h.q_despues}</b></td>
          </tr>`).join("");
    }
  }

  /* --------------------------------------------------------------------------
     Pestaña 4: Estadísticas, Curvas, Confusión y Barras F1
     -------------------------------------------------------------------------- */
  function dibujarPanelEstadisticas(metricas) {
    if (!metricas) return;
    if ($("infoTipoModelo")) $("infoTipoModelo").textContent = metricas.tipo_modelo || "—";
    if ($("cAcc")) $("cAcc").textContent = `${(metricas.accuracy_validacion * 100).toFixed(2)} %`;
    if ($("cPre")) $("cPre").textContent = metricas.precision_macro != null ? `${(metricas.precision_macro * 100).toFixed(2)} %` : "—";
    if ($("cRec")) $("cRec").textContent = metricas.recall_macro != null ? `${(metricas.recall_macro * 100).toFixed(2)} %` : "—";
    if ($("cF1")) $("cF1").textContent = metricas.f1_macro != null ? `${(metricas.f1_macro * 100).toFixed(2)} %` : "—";

    const h = metricas.historial || {};
    const ep = (h.accuracy || []).map((_, i) => i + 1);

    if ($("plotCurvas") && typeof Plotly !== "undefined") {
      Plotly.newPlot("plotCurvas", [
        { x: ep, y: h.accuracy || [], mode: "lines+markers", name: "Entrenamiento", line: { color: BLUE.cobalt, width: 2.2 }, marker: { size: 4 } },
        { x: ep, y: h.val_accuracy || [], mode: "lines+markers", name: "Validación", line: { color: BLUE.cyan, width: 2.4 }, marker: { size: 4 } }
      ], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: BLUE.plotBg,
        font: { color: BLUE.text, size: 11 },
        margin: { t: 24, l: 44, r: 12, b: 32 },
        legend: { orientation: "h", y: 1.15, x: 0 },
        xaxis: { title: "Época", gridcolor: BLUE.grid },
        yaxis: { title: "Exactitud", range: [0.5, 1.03], gridcolor: BLUE.grid }
      }, CFG);
    }

    if ($("plotLoss") && typeof Plotly !== "undefined") {
      Plotly.newPlot("plotLoss", [
        { x: ep, y: h.loss || [], mode: "lines", name: "Pérdida Train", line: { color: BLUE.indigo, width: 2 } },
        { x: ep, y: h.val_loss || [], mode: "lines", name: "Pérdida Val", line: { color: BLUE.teal, width: 2.2 } }
      ], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: BLUE.plotBg,
        font: { color: BLUE.text, size: 11 },
        margin: { t: 20, l: 44, r: 12, b: 30 },
        legend: { orientation: "h", y: 1.18, x: 0 },
        xaxis: { title: "Época", gridcolor: BLUE.grid },
        yaxis: { title: "Pérdida", gridcolor: BLUE.grid }
      }, CFG);
    }

    if ($("plotConfusion") && typeof Plotly !== "undefined") {
      Plotly.newPlot("plotConfusion", [{
        z: metricas.matriz_confusion,
        x: metricas.clases,
        y: metricas.clases,
        type: "heatmap",
        colorscale: [[0, "#060e1f"], [0.25, "#1e3a8a"], [0.65, "#2563eb"], [1, "#38bdf8"]],
        hovertemplate: "Real: %{y}<br>Predicho: %{x}<br>Muestras: %{z}<extra></extra>"
      }], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: BLUE.plotBg,
        font: { color: BLUE.text, size: 10 },
        margin: { t: 14, l: 82, r: 14, b: 74 },
        xaxis: { title: "Predicción", tickangle: -35 },
        yaxis: { title: "Real", autorange: "reversed" }
      }, CFG);
    }

    const filas = metricas.metricas_por_clase || [];
    if ($("plotF1Bars") && typeof Plotly !== "undefined" && filas.length) {
      const orden = [...filas].sort((a, b) => a.f1 - b.f1);
      Plotly.newPlot("plotF1Bars", [{
        y: orden.map((m) => m.comando.toUpperCase()),
        x: orden.map((m) => Number((m.f1 * 100).toFixed(1))),
        type: "bar",
        orientation: "h",
        marker: {
          color: orden.map((m) => m.f1 >= 0.96 ? BLUE.cyan : (m.f1 >= 0.9 ? BLUE.cobalt : BLUE.indigo))
        },
        text: orden.map((m) => `${(m.f1 * 100).toFixed(1)}%`),
        textposition: "outside",
        textfont: { size: 10, color: BLUE.ice }
      }], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: BLUE.plotBg,
        font: { color: BLUE.text, size: 10 },
        margin: { t: 14, l: 84, r: 44, b: 36 },
        xaxis: { title: "F1-Score (%)", range: [0, 112], gridcolor: BLUE.grid },
        yaxis: { gridcolor: BLUE.grid }
      }, CFG);
    }

    if ($("tablaMetricasBody")) {
      $("tablaMetricasBody").innerHTML = filas.length === 0
        ? `<tr><td colspan="5" class="muted">Reentrena para ver el desglose por comando.</td></tr>`
        : filas.map((m) => {
            const cls = m.f1 >= 0.95 ? "good" : (m.f1 >= 0.85 ? "mid" : "low");
            return `
              <tr>
                <td>${m.comando}</td>
                <td>${(m.precision * 100).toFixed(1)} %</td>
                <td>${(m.recall * 100).toFixed(1)} %</td>
                <td class="${cls}">${(m.f1 * 100).toFixed(1)} %</td>
                <td>${m.soporte}</td>
              </tr>`;
          }).join("");
    }
  }

  limpiarOnda();
  cargarEstado();
})();
