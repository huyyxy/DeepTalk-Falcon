function drawWaves(g, phase) {
  g.clearRect(0, 0, 1600, 900);
  const grad = g.createLinearGradient(0, 0, 1600, 0);
  grad.addColorStop(0, "rgba(99, 149, 255, 0.46)");
  grad.addColorStop(0.28, "rgba(59, 102, 245, 0.28)");
  grad.addColorStop(0.52, "rgba(56, 189, 248, 0.12)");
  grad.addColorStop(0.78, "rgba(56, 189, 248, 0.34)");
  grad.addColorStop(1, "rgba(52, 211, 153, 0.46)");
  g.strokeStyle = grad;
  g.lineWidth = 1.25;
  for (let i = 0; i < 44; i++) {
    g.beginPath();
    for (let x = 0; x <= 1600; x += 6) {
      const f = x / 1600;
      const y =
        652 +
        Math.sin(10.5 * f + i * 0.034 + phase) * 86 +
        Math.sin(f * 16.5 + i * 0.068 - phase * 0.65) * 48 +
        1.7 * i +
        Math.sin(6.5 * f + phase * 0.4) * i * 0.9;
      if (x === 0) g.moveTo(x, y);
      else g.lineTo(x, y);
    }
    g.stroke();
  }
}

export function drawScope(canvas, samples, stroke, fill, active) {
  if (!canvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(120, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(40, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const g = canvas.getContext("2d");
  g.clearRect(0, 0, w, h);
  const mid = h / 2;

  g.strokeStyle = "rgba(148, 163, 184, 0.16)";
  g.lineWidth = Math.max(1, dpr * 0.8);
  g.beginPath();
  g.moveTo(0, mid);
  g.lineTo(w, mid);
  g.stroke();

  if (!samples || !active) return;

  const step = Math.max(1, Math.floor(samples.length / 128));
  const amp = h * 0.44;
  g.beginPath();
  let first = true;
  for (let i = 0; i < samples.length; i += step) {
    const x = (i / (samples.length - 1)) * w;
    const v = Math.max(-1, Math.min(1, samples[i] * 2.4));
    const y = mid - v * amp;
    if (first) {
      g.moveTo(x, y);
      first = false;
    } else {
      g.lineTo(x, y);
    }
  }
  g.lineTo(w, mid);
  g.strokeStyle = stroke;
  g.lineWidth = 1.6 * dpr;
  g.lineJoin = "round";
  g.lineCap = "round";
  g.stroke();

  g.lineTo(w, mid);
  g.lineTo(0, mid);
  g.closePath();
  g.fillStyle = fill;
  g.fill();
}

export function paint() {
  const c = document.getElementById("art");
  if (!c) return;
  const g = c.getContext("2d");
  c.width = 1600;
  c.height = 900;
  drawWaves(g, 0);

  if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
  const welcome = document.getElementById("welcome");
  let phase = 0;
  let last = performance.now();
  function tick(now) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    if (welcome && !welcome.hidden && !document.hidden) {
      phase += dt * 0.35;
      drawWaves(g, phase);
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
