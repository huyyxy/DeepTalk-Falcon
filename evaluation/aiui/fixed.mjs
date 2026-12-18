// Run from the repo root against the isolated web build. Probe only in memory.
// Keep pre- and post-suppression predictions from the same target inference.
// This is a signal test, not a throughput benchmark.
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import assert from "node:assert/strict";

const require = createRequire(resolve("web/package.json"));
const { build } = require("esbuild");
const { chromium } = require("playwright-core");
const out = resolve(process.argv[2]);
const fixture = process.argv[3] || ".validation";
const conditions = process.argv[3]
  ? ["base", "smooth", "earlier", "later"]
  : ["base", "earlier", "later", "smooth", "muted", "still"];
const input = readFileSync("web/src/infer.js", "utf8");
const worker = input
  .replace(
    "let dual = false;",
    `let dual = false;
    const probe = { raw: inverse(y), visual: current.features };`,
  )
  .replace("if (total >", "probe.share = selected / total; if (total >")
  .replace("pred: inverse(y),", "pred: inverse(y), probe,");
for (const field of ["raw: inverse(y)", "probe.share", "pred: inverse(y), probe,"])
  assert(worker.includes(field), "Update probe for current infer.js");
const bundle = async (contents, dir) =>
  (
    await build({
      stdin: { contents, resolveDir: resolve(dir) },
      external: ["./runtime/*.mjs"],
      format: "esm",
      bundle: true,
      write: false,
    })
  ).outputFiles[0].text;
const harness = await bundle(
  'export * from "./test/fixture.js";export * from "./src/media.js";export * from "./src/dsp.js"',
  "web",
);
const instrumented = await bundle(worker, "web/src");

async function collect(conditions) {
  const { Channel, openFile, crop, windowData, competitor, stitch } = await import("./eval.js");
  const tracks = [[], []],
    smooth = [];
  const infer = new Channel("probe.js");
  const s = {
    face: new Channel("face.js"),
    preview(canvas, faces, at) {
      if (at < 0 || (at >= 64000 && at < 96000)) return;
      const pair = [1, 2].map((id) => faces.find((f) => f.id === id));
      if (!pair.every(Boolean) || pair[0].box[0] >= pair[1].box[0])
        throw Error("Unstable fixture IDs at " + at);
      for (const [i, f] of pair.entries()) {
        const reset = !at || at === 96000;
        smooth[i] = reset ? f.roi : f.roi.map((v, k) => (smooth[i][k] + v) / 2);
        tracks[i].push({ at, crop: crop(canvas, f.roi), smooth: crop(canvas, smooth[i]) });
      }
    },
  };
  await Promise.all([s.face.call({ load: true }), infer.call({ load: true, camera: true })]);
  await openFile(s, await (await fetch("pair.mkv")).blob());
  if (s.pcm.length !== 256 * 640) throw Error("Unexpected length");
  const refs = await Promise.all(
    [1, 2].map(async (i) => new Float32Array(await (await fetch(i + ".f32")).arrayBuffer())),
  );
  // Compare the 22 output slots with their immediate predecessors.
  function motion(x) {
    let sum = 0;
    for (let f = 25; f < 47; ++f)
      for (let y = 33; y < 55; ++y)
        for (let c = 22; c < 66; ++c) {
          const p = (88 * f + y) * 88 + c;
          sum += Math.abs(x[p] - x[p - 88 * 88]);
        }
    return sum / (22 * 22 * 44);
  }
  function cosineDelta(v, t) {
    let xy = 0,
      xx = 0,
      yy = 0;
    for (let j = t; j < v.length; j += 50) {
      const x = v[j],
        y = v[j - 1];
      xy += x * y;
      xx += x * x;
      yy += y * y;
    }
    return 1 - xy / Math.sqrt(xx * yy);
  }
  let version = 0;
  const rows = [];
  for (const condition of conditions) {
    for (const i of [0, 1]) {
      const silent = ["muted", "still"].includes(condition);
      const pcm = silent ? refs[1 - i] : s.pcm;
      const modes = ["single", "dual", "energy", "motion"];
      const outputs = modes.map(() => new Float32Array(pcm.length));
      for (const lo of [0, 96000]) {
        version++;
        const tails = [];
        for (let start = lo; start < lo + 68 * 640; start += 22 * 640) {
          const base = start - 25 * 640,
            end = start + 25 * 640;
          const seq = tracks.map((t) => t.filter((p) => p.at >= lo && p.at < end));
          const shift = condition === "earlier" ? -2 : condition === "later" ? 2 : 0;
          const key = condition === "smooth" ? "smooth" : "crop";
          const points = seq[i].map(({ at }, k) => {
            // Edge clamp within this observation window. Never fetch past end.
            const j = Math.max(0, Math.min(seq[i].length - 1, k + shift));
            return {
              at,
              crop: seq[i][condition === "still" ? 0 : j][key],
              otherId: 2 - i,
              other: seq[1 - i][j][key],
            };
          });
          const { audio, mouth } = windowData(pcm, 0, points, lo, end, base + 22720);
          const other = competitor(points, base, start, start + 22 * 640);
          if (!other) throw Error("Missing competitor");
          const {
            pred,
            dual,
            gpu,
            probe: { raw, visual, share },
          } = await infer.call({
            audio,
            mouth,
            other,
            tag: { version, base },
          });
          const targetMotion = motion(mouth),
            otherMotion = motion(other);
          const energy = dual && share < 0.5;
          const use = [false, dual, energy, energy || (dual && otherMotion > 1.5 * targetMotion)];
          rows.push({
            condition,
            id: i + 1,
            start,
            gpu,
            share,
            targetMotion,
            otherMotion,
            use,
            delta: Array.from({ length: 22 }, (_, k) => cosineDelta(visual, 25 + k)),
          });
          for (const [m, yes] of use.entries()) {
            const block = stitch(yes ? pred : raw, start, 22 * 640, tails[m], start - base);
            outputs[m].set(block.data, start);
            tails[m] = block.tail;
          }
        }
      }
      for (const [m, mode] of modes.entries())
        await window.save(
          condition + "-" + (i + 1) + "-" + mode,
          new Uint8Array(outputs[m].buffer).toBase64(),
        );
    }
  }
  infer.close();
  return rows;
}

const browser = await chromium.launch({ channel: "chrome", args: ["--disable-audio-output"] });
try {
  const page = await browser.newPage();
  for (const [name, body] of [
    ["app.js", ""],
    ["eval.js", harness],
    ["probe.js", instrumented],
  ])
    await page.route("**/" + name, (r) =>
      r.fulfill({
        body,
        contentType: "text/javascript",
        headers: {
          "Cross-Origin-Embedder-Policy": "require-corp",
          "Cross-Origin-Opener-Policy": "same-origin",
        },
      }),
    );
  await page.route("**/pair.mkv", (r) => r.fulfill({ path: resolve(fixture, "pair.mkv") }));
  for (const [i, name] of ["falcon", "medium-falcon"].entries()) {
    const body = execFileSync("ffmpeg", [
      "-v",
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
    await page.route("**/" + (i + 1) + ".f32", (r) => r.fulfill({ body }));
  }
  await page.exposeFunction("save", (name, bytes) => {
    assert(/^[a-z]+-[12]-[a-z]+$/.test(name));
    writeFileSync(resolve(out, name + ".f32"), Buffer.from(bytes, "base64"), { flag: "wx" });
  });
  await page.goto(process.env.FALCON_URL || "http://127.0.0.1:8173/");
  const rows = await page.evaluate(collect, conditions);
  assert.equal(rows.length, conditions.length * 16);
  writeFileSync(resolve(out, "trace.json"), JSON.stringify(rows), { flag: "wx" });
} finally {
  await browser.close();
}
