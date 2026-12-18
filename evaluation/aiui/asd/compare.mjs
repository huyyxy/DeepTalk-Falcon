// From DeepTalk-Falcon: node evaluation/aiui/asd/compare.mjs [../DeepTalk-ASD] [fixture directory]
// Chrome + ffmpeg + Falcon web/node_modules + local ASD sources and weights.
// No server, dist build, camera, new tracker, or writes to either project.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

const require = createRequire(resolve("web/package.json"));
const { build } = require("esbuild");
const { chromium } = require("playwright-core");
const asd = resolve(process.argv[2] || "../DeepTalk-ASD");
const fixture = resolve(process.argv[3] || ".validation");
const segments = [0, 150]; // frames, same 68-frame scoring ranges as quality.mjs
const ids = [1, 2];
const references = ["falcon", "medium-falcon"].map((name) => {
  const b = execFileSync("ffmpeg", [
    "-loglevel",
    "error",
    "-i",
    resolve(fixture, name + ".wav"),
    "-t",
    "10.24",
    "-ar",
    "16000",
    "-ac",
    "1",
    "-f",
    "f32le",
    "-",
  ]);
  assert.equal(b.length, 4 * 256 * 640);
  const x = new Float32Array(b.buffer, b.byteOffset, b.length / 4);
  return Array.from(
    { length: 256 },
    (_, f) => x.subarray(f * 640, (f + 1) * 640).reduce((sum, v) => sum + v * v, 0) > 640 * 1e-5,
  );
});

// Bundle the existing workers in memory. Playwright serves only these local assets.
const routes = new Map([["/", { contentType: "text/html", body: "<!doctype html>" }]]);
for (const [url, entry] of [
  [
    "/fixture.js",
    {
      stdin: {
        resolveDir: resolve("web"),
        contents: 'export * from "./test/fixture.js";export * from "./src/media.js"',
      },
    },
  ],
  ["/face.js", { entryPoints: ["web/src/face.js"] }],
  ["/inference.js", { entryPoints: [resolve(asd, "web/src/inference.js")] }],
]) {
  const bundle = await build({
    ...entry,
    format: "esm",
    bundle: true,
    write: false,
    nodePaths: [resolve("web/node_modules")],
    external: ["./runtime/*.mjs"],
  });
  routes.set(url, { contentType: "text/javascript", body: bundle.outputFiles[0].text });
}
for (const name of [
  "inspireface.mjs",
  "inspireface.wasm",
  "ort.wasm.min.mjs",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
]) {
  routes.set("/runtime/" + name, {
    path:
      (name.startsWith("ort") ? "web/node_modules/onnxruntime-web/dist/" : "web/native/runtime/") + name,
    contentType: name.endsWith(".wasm") ? "application/wasm" : "text/javascript",
  });
}
routes.set("/models/Pikachu", { path: "weights/Pikachu" });
routes.set("/pair.mkv", { path: resolve(fixture, "pair.mkv") });
const weights = {};
for (const name of ["audio_frontend", "visual_frontend", "av_backend", "silero_vad"]) {
  const path = resolve(asd, "weights/" + name + ".onnx");
  const bytes = readFileSync(path);
  weights[name] = { bytes: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") };
  routes.set("/models/" + name + ".onnx", { path });
}

async function replay({ segments, ids }) {
  const { openFile, crop, Channel } = await import("./fixture.js");
  const frames = [],
    recropMs = [];
  const ctx = new OffscreenCanvas(112, 112).getContext("2d", { willReadFrequently: true });
  // Same half-box geometry as ASD web/src/app.js faceCrop, using Falcon's smoothed mouth.
  function recrop(canvas, { box: [l, t, r, b], roi }) {
    const w = (r - l) / 2,
      h = (b - t) / 2;
    const x = Math.max(l, Math.min(r - w, roi[0] - w / 2));
    const y = Math.max(t, Math.min(b - h, roi[1] - h / 2));
    ctx.drawImage(canvas, x, y, w, h, 0, 0, 112, 112);
    const rgba = ctx.getImageData(0, 0, 112, 112).data;
    const pixels = new Uint8Array(112 * 112);
    for (let i = 0; i < pixels.length; ++i)
      pixels[i] = Math.round(0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2]);
    return pixels;
  }
  const sample = {
    face: new Channel("face.js"),
    preview(canvas, faces, at) {
      const f = at / 640;
      if (!segments.some((start) => f >= start && f < start + 75)) return;
      const pair = ids.map((id) => faces.find((face) => face.id === id));
      if (!Number.isInteger(f) || !pair.every(Boolean) || pair[0].box[0] >= pair[1].box[0])
        throw Error("Expected stable left/right IDs at frame " + f);
      const begin = performance.now();
      const regions = pair.map((face) => recrop(canvas, face));
      recropMs.push(performance.now() - begin);
      frames[f] = pair.map(({ roi }, i) => {
        const gray = crop(canvas, roi);
        // Explicit cheap control: nearest-neighbor resize, without changing crop bounds.
        const resized = new Uint8Array(112 * 112);
        for (let y = 0; y < 112; ++y)
          for (let x = 0; x < 112; ++x)
            resized[112 * y + x] =
              gray[96 * Math.floor(((y + 0.5) * 96) / 112) + Math.floor(((x + 0.5) * 96) / 112)];
        return { gray, resized, recrop: regions[i] };
      });
    },
  };
  await sample.face.call({ load: true });
  await openFile(sample, await (await fetch("pair.mkv")).blob());
  if (sample.pcm.length !== 256 * 640) throw Error("Unexpected pair length");

  async function load(role) {
    const ch = new Channel("inference.js");
    // Unlike Falcon's worker, ASD sends download notifications before replying.
    const reply = ch.worker.onmessage;
    ch.worker.onmessage = (e) => {
      if (!e.data.progress) reply(e);
    };
    await ch.call({ type: "load", role });
    return ch;
  }
  const asd = await load("asd");
  async function classify(first, kind) {
    const begin = performance.now();
    const pcm = sample.pcm.slice(first * 640, (first + 9) * 640);
    const faces = ids.map((id, i) => {
      const pixels = new Uint8Array(9 * 112 * 112);
      for (let j = 0; j < 9; ++j) pixels.set(frames[first + j][i][kind], j * 112 * 112);
      return { id, pixels };
    });
    const scores = await asd.call({ type: "classify", pcm, faces }, [
      pcm.buffer,
      ...faces.map((face) => face.pixels.buffer),
    ]);
    return {
      ms: performance.now() - begin,
      scores: ids.map((id) => scores.find((s) => s.id === id).score),
    };
  }
  for (let i = 0; i < 3; ++i) await classify(0, "recrop");
  const windows = {};
  for (const start of segments) {
    // Last center block [66,69) uses video through frame 71; scoring stops before 68.
    for (let f = start; f <= start + 63; f += 3) {
      const w = (windows[f] = {});
      for (const kind of f % 2 ? ["resized", "recrop"] : ["recrop", "resized"])
        w[kind] = await classify(f, kind);
      w.motion = ids.map((_, i) => {
        let sum = 0;
        for (let j = f; j < f + 8; ++j) {
          const a = frames[j][i].gray,
            b = frames[j + 1][i].gray;
          for (let p = 0; p < a.length; ++p) sum += Math.abs(a[p] - b[p]);
        }
        return sum / (8 * 96 * 96);
      });
    }
  }
  asd.close();
  const vad = await load("vad");
  const mixture = [];
  for (let start = 0; start < sample.pcm.length; start += 512) {
    const begin = performance.now();
    const samples = sample.pcm.slice(start, start + 512);
    const value = await vad.call({ type: "voice", samples, start }, [samples.buffer]);
    mixture.push({ value, ms: performance.now() - begin });
  }
  vad.close();
  return { windows, mixture, recropMs };
}

function timing(values, period) {
  values.sort((a, b) => a - b);
  const p = (q) => values[Math.ceil(q * values.length) - 1];
  return {
    n: values.length,
    p50_ms: p(0.5),
    p95_ms: p(0.95),
    mean_over_period: values.reduce((a, b) => a + b, 0) / (values.length * period),
  };
}

function metrics(rows, key, threshold) {
  const pos = rows.filter((r) => r.active),
    neg = rows.filter((r) => !r.active);
  const on = (r) => r[key] > threshold;
  const tp = pos.filter(on).length,
    fp = neg.filter(on).length;
  let wins = 0;
  for (const x of pos) for (const y of neg) wins += x[key] > y[key] ? 1 : x[key] === y[key] ? 0.5 : 0;
  return {
    tp,
    fp,
    recall: tp / pos.length,
    fpr: fp / neg.length,
    auc: wins / (pos.length * neg.length),
  };
}

const browser = await chromium.launch({ channel: "chrome", args: ["--disable-audio-output"] });
try {
  const page = await browser.newPage();
  await page.route("**/*", (route) => {
    const asset = routes.get(new URL(route.request().url()).pathname);
    return asset
      ? route.fulfill({
          ...asset,
          headers: {
            "Cross-Origin-Opener-Policy": "same-origin",
            "Cross-Origin-Embedder-Policy": "require-corp",
          },
        })
      : route.abort();
  });
  await page.goto("http://127.0.0.1/");
  const { windows, mixture, recropMs } = await page.evaluate(replay, { segments, ids });
  const samples = Object.values(windows);
  assert.equal(samples.length, 44);
  assert.equal(mixture.length, 320);
  const cost = {
    recrop_two_faces: timing(recropMs, 40),
    classify_recrop: timing(
      samples.map((w) => w.recrop.ms),
      120,
    ),
    classify_resize: timing(
      samples.map((w) => w.resized.ms),
      120,
    ),
    silero: timing(
      mixture.slice(3).map((m) => m.ms),
      32,
    ),
  };
  const scores = {};
  for (const [mode, offset] of [
    ["available", 9],
    ["backfill_center", 3],
  ]) {
    scores[mode] = references.map((ref, i) => {
      const rows = [];
      for (const start of segments) {
        for (let j = offset; j < 68; ++j) {
          const f = start + j;
          const w = windows[start + 3 * Math.floor((j - offset) / 3)];
          const pair = w.recrop.scores;
          rows.push({
            active: ref[f],
            recrop: w.recrop.scores[i],
            resized: w.resized.scores[i],
            motion: w.motion[i],
            other: references[1 - i][f],
            lead: pair[i] - pair[1 - i],
            moreMotion: w.motion[i] > w.motion[1 - i],
            silero: mixture[Math.floor((f * 640) / 512) - 1].value,
          });
        }
      }
      const positive = rows.filter((r) => r.active).length;
      // Single-active proxy only. Avoid forcing a winner in overlap or silence.
      const solo = rows.filter((r) => r.active && !r.other);
      const bystander = rows.filter((r) => !r.active && r.other);
      const clear = (r) => r.recrop >= 0.5 && r.lead >= 0.5;
      return {
        id: ids[i],
        positive,
        negative: rows.length - positive,
        unavailable: 136 - rows.length,
        sole_active: {
          n: solo.length,
          more_motion: solo.filter((r) => r.moreMotion).length,
          higher_score: solo.filter((r) => r.lead > 0).length,
          clear: solo.filter(clear).length,
        },
        other_only: {
          n: bystander.length,
          open: bystander.filter((r) => r.recrop > 0).length,
          clear: bystander.filter(clear).length,
        },
        recrop: metrics(rows, "recrop", 0),
        resized: metrics(rows, "resized", 0),
        motion: metrics(rows, "motion", 4),
        silero_at_frame_start: metrics(rows, "silero", 0.5),
      };
    });
  }
  console.log(
    JSON.stringify(
      { chrome: browser.version(), weights, cost, scores },
      (_, value) => (typeof value === "number" ? +value.toFixed(5) : value),
      2,
    ),
  );
} finally {
  await browser.close();
}
