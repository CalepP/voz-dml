/* ============================================================================
   Fondo espectral animado en paleta Azul Cobalto / Cian Eléctrico / Índigo
   ============================================================================ */
(function () {
  "use strict";
  const canvas = document.getElementById("heroWave");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  let w = 0, h = 0, dpr = 1;

  const peaks = [
    { pos: 0.22, amp: 0.44, spread: 0.085, phase: 0.0 },
    { pos: 0.50, amp: 0.34, spread: 0.095, phase: 1.9 },
    { pos: 0.80, amp: 0.90, spread: 0.095, phase: 3.3 }
  ];

  const particles = Array.from({ length: 48 }, (_, i) => ({
    x: ((i * 67 + 11) % 100) / 100,
    y: ((i * 39 + 19) % 100) / 100,
    r: 0.9 + (i % 3) * 0.6,
    s: 0.35 + (i % 5) * 0.14
  }));

  function resize() {
    const rect = canvas.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    w = Math.max(320, rect.width || window.innerWidth * 0.72);
    h = Math.max(320, rect.height || 520);
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  resize();
  window.addEventListener("resize", resize);

  function draw(ts) {
    const t = ts * 0.0006;
    ctx.clearRect(0, 0, w, h);

    // Resplandor azul-cian radial
    const glow = ctx.createRadialGradient(w * 0.78, h * 0.48, 10, w * 0.78, h * 0.48, w * 0.48);
    glow.addColorStop(0, "rgba(56, 189, 248, 0.26)");
    glow.addColorStop(0.42, "rgba(59, 130, 246, 0.14)");
    glow.addColorStop(0.75, "rgba(99, 102, 241, 0.06)");
    glow.addColorStop(1, "rgba(5, 10, 20, 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, w, h);

    // Partículas luminosas cian-hielo
    for (const p of particles) {
      const px = p.x * w;
      const py = ((p.y + Math.sin(t * p.s + p.x * 11) * 0.025 + 1) % 1) * h;
      const alpha = 0.12 + 0.22 * (0.5 + 0.5 * Math.sin(t * 2.1 + p.x * 16));
      ctx.fillStyle = `rgba(125, 211, 252, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(px, py, p.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Barras espectrales verticales en degradado cian -> cobalto -> índigo
    const step = 11;
    const barW = 2.6;
    const baseY = h * 0.9;
    const count = Math.floor(w / step);

    for (let i = 0; i < count; i++) {
      const nx = i / count;
      let env = 0.045;
      for (const pk of peaks) {
        const dist = (nx - pk.pos) / pk.spread;
        const pulse = 0.88 + 0.12 * Math.sin(t * 1.65 + pk.phase + nx * 6);
        env += pk.amp * pulse * Math.exp(-0.5 * dist * dist);
      }
      const ripple = 0.05 * Math.sin(i * 0.55 - t * 2.5) + 0.03 * Math.cos(i * 1.15 + t * 1.5);
      const bh = Math.max(8, Math.min(h * 0.86, (env + ripple) * h * 0.78));
      const x = i * step + 4;
      const y = baseY - bh;

      const grad = ctx.createLinearGradient(0, y, 0, baseY);
      grad.addColorStop(0, "rgba(186, 230, 253, 0.92)");
      grad.addColorStop(0.25, "rgba(56, 189, 248, 0.75)");
      grad.addColorStop(0.62, "rgba(59, 130, 246, 0.42)");
      grad.addColorStop(0.88, "rgba(99, 102, 241, 0.18)");
      grad.addColorStop(1, "rgba(5, 10, 20, 0)");

      ctx.fillStyle = grad;
      ctx.fillRect(x, y, barW, bh);
    }

    requestAnimationFrame(draw);
  }

  requestAnimationFrame(draw);
})();
