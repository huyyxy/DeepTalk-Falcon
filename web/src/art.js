const icons = {
  shield: "M12 2 3 6v5q0 7 9 11 9-4 9-11V6z M8 12l3 3 5-6",
  video: "M3 5h18v14H3z M10 9l5 3-5 3z",
  camera: "M3 6h12v12H3z M15 10l6-4v12l-6-4",
  headphones:
    "M3 15v-3a9 9 0 0 1 18 0v3 M3 14q0-2 2-2h2v9H5q-2 0-2-2z M21 14q0-2-2-2h-2v9h2q2 0 2-2z",
  user: "M15 8a4 4 0 1 1-8 0 4 4 0 0 1 8 0 M3 21q0-6 8-6t8 6 M17 5q5 3 0 6 M19 15q3 1 3 5",
  focus:
    "M3 8V3h5 M16 3h5v5 M3 16v5h5 M16 21h5v-5 M15 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0 M7 18q5-6 10 0",
};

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

export function paint() {
  for (const el of document.querySelectorAll("[data-icon]")) {
    if (!el.querySelector("svg")) {
      el.innerHTML =
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' +
        icons[el.dataset.icon] +
        '"/></svg>';
    }
  }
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
