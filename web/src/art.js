const icons = {
  shield: "M12 2 3 6v5q0 7 9 11 9-4 9-11V6z M8 12l3 3 5-6",
  video: "M3 5h18v14H3z M10 9l5 3-5 3z",
  camera: "M3 6h12v12H3z M15 10l6-4v12l-6-4",
  folder: "M2 6q0-2 2-2h5l3 3h8q2 0 2 2l-2 10H4q-2 0-2-2z M3 10h18",
  headphones:
    "M3 15v-3a9 9 0 0 1 18 0v3 M3 14q0-2 2-2h2v9H5q-2 0-2-2z M21 14q0-2-2-2h-2v9h2q2 0 2-2z",
  user: "M15 8a4 4 0 1 1-8 0 4 4 0 0 1 8 0 M3 21q0-6 8-6t8 6 M17 5q5 3 0 6 M19 15q3 1 3 5",
  focus:
    "M3 8V3h5 M16 3h5v5 M3 16v5h5 M16 21h5v-5 M15 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0 M7 18q5-6 10 0",
  clock: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0 M12 6v6l4 2",
  wave: "M2 10v4 M6 6v12 M10 2v20 M14 7v10 M18 4v16 M22 10v4",
};
export function paint() {
  for (const el of document.querySelectorAll("[data-icon]"))
    el.innerHTML =
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' +
      icons[el.dataset.icon] +
      '"/></svg>';
  const c = document.getElementById("art"),
    g = c.getContext("2d");
  c.width = 1600;
  c.height = 900;
  for (let i = 0; i < 48; i++) {
    g.beginPath();
    for (let x = 0; x <= 1600; x += 4) {
      const f = x / 1600,
        y =
          638 +
          Math.sin(11 * f + i * 0.032) * 91 +
          Math.sin(f * 17 + i * 0.07) * 55 +
          1.8 * i +
          Math.sin(7 * f) * i;
      g.lineTo(x, y);
    }
    const grad = g.createLinearGradient(0, 0, 1600, 0);
    grad.addColorStop(0, "#6595ff85");
    grad.addColorStop(0.26, "#406df646");
    grad.addColorStop(0.5, "#405ddb10");
    grad.addColorStop(0.78, "#477afb52");
    grad.addColorStop(1, "#61dedc95");
    g.strokeStyle = grad;
    g.lineWidth = 1.3;
    g.stroke();
  }
}
