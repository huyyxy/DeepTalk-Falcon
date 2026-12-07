// Compare full WASM with the cached camera path on identical inputs.
import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const browser = await chromium.launch({
  channel: "chrome",
  args: ["--disable-audio-output"],
});
try {
  const p = await browser.newPage();
  await p.goto(process.env.FALCON_URL || "http://127.0.0.1:8173/");
  const result = await p.evaluate(async () => {
    let w = new Worker("./infer.js", { type: "module" });
    const call = (data) =>
      new Promise((resolve, reject) => {
        w.onmessage = ({ data }) =>
          data.error ? reject(Error(data.error)) : resolve(data.result);
        w.onerror = reject;
        w.postMessage(data);
      });
    const threads = await call({ load: true });
    let seed = 25;
    const rand = () =>
      (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296 - 0.5;
    const size = 88 * 88;
    const inputs = Float32Array.from({ length: 260 * size }, () => rand() * 4);
    const x = Float32Array.from({ length: 260 * 640 }, () => rand() * 0.1);
    const full = [],
      cached = [];
    let err = 0,
      energy = 0,
      frames = 0;
    const run = async (i, reuse) => {
      const start = i * 16;
      const mouth = inputs.slice(size * start, size * (start + 50)),
        audio = x.slice(start * 640, (start + 50) * 640);
      return call({
        mouth,
        audio,
        tag: reuse ? { version: 1, base: start * 640 } : undefined,
      });
    };
    await run(0, false);
    const ref = [];
    for (let i = 0; i < 12; i++) {
      const { pred, ms } = await run(i, false);
      ref.push(pred);
      full.push(ms);
    }
    w.terminate();
    w = new Worker("./infer.js", { type: "module" });
    await call({ load: true, camera: true });
    let gpu = false;
    for (let i = 0; i < 12; i++) {
      const o = await run(i, true);
      for (let j = 0; j < 32000; j++) {
        err += (ref[i][j] - o.pred[j]) ** 2;
        energy += ref[i][j] ** 2;
      }
      gpu = o.gpu;
      cached.push(o.ms);
      frames += o.frames;
    }
    w.terminate();
    return {
      threads,
      gpu,
      full,
      cached,
      frames,
      relativeL2: Math.sqrt(err / energy),
    };
  });
  console.log(result);
  assert.equal(result.frames, 50 + 11 * 24);
  assert(result.relativeL2 < 1e-4);
  // Scheduled gaps after the first returned block, including worker backlog.
  function schedule(ms, period, buffer) {
    let worker = 0,
      end = 0,
      gap = 0;
    for (let i = 0; i < ms.length; i++) {
      worker = Math.max(worker, i * period) + ms[i];
      if (i > 0) gap += Math.max(0, worker - end);
      end = Math.max(worker + (i === 0 ? buffer : 0), end) + period;
    }
    return gap;
  }
  console.log(
    "modeled ms",
    schedule(result.full, 500, 15),
    schedule(result.cached, 640, 180),
  );
} finally {
  await browser.close();
}
