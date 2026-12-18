// Only the in-memory diagnostic variants change ONNX nodes. The baseline
// separator and the worker used for timed 8 ms calls are the shipped files.
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { spawn, execFileSync } from "node:child_process";
import { once } from "node:events";
import { cpus } from "node:os";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { summarize } from "./score.mjs";
const web = fileURLToPath(new URL("../../../web/", import.meta.url));
const requireWeb = createRequire(web + "package.json");
const { chromium } = requireWeb("playwright-core");
const { build } = requireWeb("esbuild");
const FFT = requireWeb("fft.js");
const control = process.env.CONTROL === "1";
// In the control only, scan +/-240 ms of sample-accurate displacement
// between a fixed central prediction and its target. Sum across windows
// BEFORE choosing the best lag for each speaker/graph.
const lags = new Map();
const fft = new FFT(65536);
function accumulate(key, second, id, b64) {
  const bytes = Buffer.from(b64, "base64");
  const x = new Float32Array(bytes.buffer, bytes.byteOffset, 32000);
  const ref = refs[id];
  const y = new Float32Array(
    ref.buffer,
    ref.byteOffset + second * 16000 * 4,
    32000,
  );
  const a = new Float64Array(fft.size),
    b = new Float64Array(fft.size);
  a.set(x.subarray(3840, 28160), 3840);
  b.set(y);
  const sums = new Float64Array(32001);
  let xx = 0;
  for (let i = 0; i < 32000; i++) {
    xx += a[i] * a[i];
    sums[i + 1] = sums[i] + b[i] * b[i];
  }
  const A = fft.createComplexArray(),
    B = fft.createComplexArray(),
    out = fft.createComplexArray();
  fft.realTransform(A, a);
  fft.realTransform(B, b);
  for (let i = 0; i <= fft.size; i += 2) {
    const r = A[i],
      j = A[i + 1];
    A[i] = r * B[i] + j * B[i + 1];
    A[i + 1] = r * B[i + 1] - j * B[i];
  }
  fft.completeSpectrum(A);
  fft.inverseTransform(out, A);
  const t = lags.get(key) ?? {
    xx: 0,
    xy: new Float64Array(7681),
    yy: new Float64Array(7681),
  };
  lags.set(key, t);
  t.xx += xx;
  for (let i = 0; i <= 7680; i++) {
    t.xy[i] += out[2 * ((i - 3840 + fft.size) % fft.size)];
    t.yy[i] += sums[i + 24320] - sums[i];
  }
}
const { onnx } = requireWeb(
  "./node_modules/onnxruntime-web/lib/onnxjs/ort-schema/protobuf/onnx.js",
);
const sha = (x) => createHash("sha256").update(x).digest("hex");
const input = web + "../.validation/";
const videoPath = input + "web-monitor/monitor.mp4";
const video = await readFile(videoPath).catch(async (error) => {
  if (error.code !== "ENOENT") throw error;
  await mkdir(input + "web-monitor", { recursive: true });
  // Generate a 40-second fixture.
  execFileSync("ffmpeg", [
    "-loglevel",
    "error",
    "-n",
    ...["s1.mp4", "medium-s1.mp4", "falcon.wav", "medium-falcon.wav"].flatMap(
      (f) => ["-i", input + f],
    ),
    "-filter_complex",
    "[0:v]scale=360:640[l];[1:v]scale=360:640[r];[l][r]hstack=inputs=2[v];[2:a][3:a]amix=inputs=2:normalize=0[m]",
    "-map",
    "[v]",
    "-map",
    "[m]",
    "-t",
    "40",
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-c:a",
    "aac",
    videoPath,
  ]);
  return readFile(videoPath);
});
const refs = ["falcon", "medium-falcon"].map((name) =>
  execFileSync(
    "ffmpeg",
    [
      "-loglevel",
      "error",
      "-i",
      input + name + ".wav",
      "-t",
      "40",
      "-ar",
      "16000",
      "-ac",
      "1",
      "-f",
      "f32le",
      "-",
    ],
    { maxBuffer: 4e6 },
  ),
);
for (const data of refs) assert.equal(data.length, 40 * 16000 * 4);
const original = await readFile(web + "dist/models/falcon_separator.onnx");
assert.equal(
  sha(original),
  "5be43005f86f449972586c5f8ff5035cd3296c9be881e74c15fadb63f8fb2250",
);
// Remove just the time reduction in the first part of cLNhw. Leave
// frequency/channel statistics and the left-to-right cumulative stage intact.
function graph(noTime, left, perBin = false) {
  const m = onnx.ModelProto.decode(original);
  const nodes = m.graph.node;
  const skip = new Set();
  let count = 0,
    conv = 0;
  for (const [i, n] of nodes.entries()) {
    if (
      noTime &&
      n.opType === "ReduceMean" &&
      n.attribute
        .find((a) => a.name === "axes")
        .ints.map(Number)
        .join() === "2"
    ) {
      if (perBin) {
        // Keep the channel mean only at each time/frequency. In this
        // ONNX graph each time mean directly follows a frequency mean.
        const prev = nodes[i - 1];
        assert.equal(prev.opType, "ReduceMean");
        assert.equal(
          prev.attribute
            .find((a) => a.name === "axes")
            .ints.map(Number)
            .join(),
          "3",
        );
        assert.equal(n.input[0], prev.output[0]);
        prev.opType = "Identity";
        prev.attribute = [];
      }
      n.opType = "Identity";
      n.attribute = [];
      count++;
    }
    if (perBin && n.opType === "CumSum" && nodes[i - 2].opType === "Add") {
      // Keep both sets of learned scale/bias but remove cumulative
      // moments. This is one diagnostic mapping, not a trained release.
      assert.equal(nodes[i + 14].opType, "Div");
      assert.equal(nodes[i + 15].opType, "Mul");
      assert.equal(nodes[i + 15].input[0], nodes[i + 14].output[0]);
      nodes[i + 15].input[0] = nodes[i - 2].output[0];
      for (let j = i - 1; j <= i + 14; j++) skip.add(j);
    }
    if (left && n.opType === "Conv") {
      const p = n.attribute.find((a) => a.name === "pads").ints;
      if (p.length === 4 && Number(p[2]) > 0) {
        assert.equal(Number(p[0]), Number(p[2]));
        p[0] = 2 * Number(p[0]);
        p[2] = 0;
        conv++;
      }
    }
  }
  assert.equal(count, noTime ? 106 : 0);
  assert.equal(conv, left ? 50 : 0);
  if (perBin) {
    assert.equal(skip.size, 53 * 16);
    m.graph.node = nodes.filter((n, i) => !skip.has(i));
    assert(!m.graph.node.some((n) => n.opType === "CumSum"));
    const used = new Set(m.graph.node.flatMap((n) => n.input));
    m.graph.initializer = m.graph.initializer.filter((n) => used.has(n.name));
  }
  return Buffer.from(onnx.ModelProto.encode(m).finish());
}
const variants = {
  noTime: graph(true, false),
  left: graph(false, true),
  both: graph(true, true),
  perBin: graph(true, true, true),
};
const infer = await readFile(web + "src/infer.js", "utf8");
const code =
  infer.slice(0, infer.indexOf("self.onmessage =")) +
  `
export {load, features, separator, ort, spectrum, inverse, tensor};
export * from './dsp.js';
export * from './media.js';
export * from '../test/fixture.js';`;
const moduleCode = (
  await build({
    stdin: { contents: code, resolveDir: web + "src" },
    bundle: true,
    format: "esm",
    external: ["./runtime/*.mjs"],
    write: false,
  })
).outputFiles[0].text;
const files = {
  "probe.js": moduleCode,
  "app.js": "",
  video: video,
  "0.f32": refs[0],
  "1.f32": refs[1],
};
for (const [name, data] of Object.entries(variants))
  files[name + ".onnx"] = data;
const server = spawn(process.execPath, ["serve.mjs"], {
  cwd: web,
  env: { ...process.env, PORT: process.env.PROBE_PORT || "18351" },
  stdio: ["ignore", "pipe", "inherit"],
});
let browser;
try {
  const url = await Promise.race([
    once(server.stdout, "data").then(([b]) => b.toString().trim()),
    once(server, "exit").then(() => {
      throw Error("Server exited");
    }),
  ]);
  browser = await chromium.launch({
    channel: "chrome",
    args: ["--disable-audio-output"],
  });
  const page = await browser.newPage({ serviceWorkers: "block" });
  page.on("console", (m) => {
    if (m.text().startsWith("#") || m.type() === "error")
      console.error(m.text().slice(0, 210));
  });
  await page.route("**/*", (r) => {
    const u = new URL(r.request().url()),
      k = u.pathname.slice(1);
    if (u.origin !== new URL(url).origin) return r.abort();
    if (Object.hasOwn(files, k))
      return r.fulfill({
        body: files[k],
        contentType: k.endsWith(".js")
          ? "text/javascript"
          : "application/octet-stream",
        headers: { "Cross-Origin-Embedder-Policy": "require-corp" },
      });
    return r.continue();
  });
  await page.goto(url);
  if (control) await page.exposeFunction("raw", accumulate);
  const smoke = process.env.SMOKE === "1";
  const result = await page.evaluate(
    async ({ smoke, control }) => {
      const {
        Channel,
        openFile,
        crop,
        mouths,
        features,
        load,
        ort,
        tensor,
        inverse,
        spectrum,
      } = await import("./probe.js");
      const tracks = [[], []];
      const face = new Channel("face.js");
      await face.call({ load: true, camera: true });
      await openFile(
        {
          face,
          preview(canvas, faces, at) {
            if (at < 12 * 16000 || at >= 36 * 16000) return;
            for (const f of faces) {
              if (!tracks[f.id - 1]) continue;
              if ((f.id === 1) !== f.roi[0] < 360)
                throw Error("Speaker changed");
              tracks[f.id - 1].push({ at, crop: crop(canvas, f.roi) });
            }
          },
        },
        await (await fetch("video")).blob(),
      );
      const refs = await Promise.all(
        [0, 1].map(
          async (id) =>
            new Float32Array(await (await fetch(id + ".f32")).arrayBuffer()),
        ),
      );
      const pcm = refs[0].map((a, i) => a + refs[1][i]);
      const check = (ok, m) => {
        if (!ok) throw Error(m);
      };
      for (const t of tracks)
        check(
          t.length === 600 && t.every((f, i) => f.at === 192000 + i * 640),
          "Missing mouth input",
        );
      console.log("# Face tracks ready");
      // Serial calls at adjacent source positions. Deliberately no playback:
      // measure service time, without treating offline throughput as monitor lag.
      const worker = new Channel("infer.js");
      const threads = await worker.call({ load: true, camera: true });
      const cadence = [];
      for (let i = -2; i < (smoke ? 2 : 24); i++) {
        const end = 16 * 16000 + i * 128,
          base = end - 32000;
        const mouth = mouths(
          tracks[1].filter((f) => f.at < end),
          base,
        );
        const audio = pcm.slice(base, end);
        const a = performance.now();
        const v = await worker.call(
          { audio, mouth, tag: { version: 1, base } },
          [audio.buffer, mouth.buffer],
        );
        const ms = performance.now() - a;
        const samples = v.pred.slice(32000 - 1920 - 128, 32000 - 1920);
        check(
          v.gpu && samples.length === 128 && samples.every(Number.isFinite),
          "Cadence worker failed",
        );
        if (i >= 0)
          cadence.push({
            base,
            sourceStart: end - 1920 - 128,
            frames: v.frames,
            workerMs: v.ms,
            roundTripMs: ms,
            energy: samples.reduce((s, x) => s + x * x, 0),
          });
      }
      worker.close();
      console.log("# Serial 8 ms calls complete");
      check(
        (await load({ camera: true })) === threads,
        "Inconsistent thread count",
      );
      const original = (await import("./probe.js")).separator;
      const cases = [],
        cut = 17920; // 1.120 s in each 2 s window
      const wrap = (a) => tensor(spectrum(a), [1, 3, 251, 129]);
      const offsets = smoke
        ? [12]
        : Array.from({ length: 12 }, (_, i) => 12 + i * 2);
      for (const second of offsets) {
        const start = second * 16000,
          alt = (second < 24 ? second + 12 : second - 12) * 16000;
        const x = pcm.slice(start, start + 32000);
        const changed = x.slice();
        if (control) {
          // No splice, same speech and same video. Fade the future down
          // to half amplitude, with zero slope at both ends of the ramp.
          for (let i = cut; i < x.length; i++)
            changed[i] =
              x[i] *
              (0.75 + 0.25 * Math.cos(Math.PI * Math.min(1, (i - cut) / 640)));
        } else changed.set(pcm.subarray(alt + cut, alt + 32000), cut);
        check(
          changed.subarray(0, cut).every((v, i) => v === x[i]) &&
            changed.some((v, i) => v !== x[i]),
          "Audio edit",
        );
        for (const id of [0, 1]) {
          const mouth = mouths(tracks[id], start);
          const alternate = mouths(tracks[id], alt);
          const same = mouth.slice();
          same.set(alternate.subarray(28 * 88 * 88), 28 * 88 * 88);
          check(
            same.subarray(0, 28 * 88 * 88).every((v, i) => v === mouth[i]) &&
              same.some((v, i) => v !== mouth[i]),
            "Video edit",
          );
          const vis = async (m) =>
            tensor((await features(m)).slice(), [1, 512, 50]);
          const visual = await vis(mouth),
            other = control ? null : await vis(same);
          cases.push({
            id,
            second,
            x: wrap(x),
            edit: wrap(changed),
            visual,
            other,
          });
        }
      }
      const dots = (x, y, from, to) => {
        let xx = 0,
          yy = 0,
          xy = 0,
          diff = 0,
          peak = 0;
        for (let j = from; j < to; j++) {
          xx += x[j] * x[j];
          yy += y[j] * y[j];
          xy += x[j] * y[j];
          diff += (x[j] - y[j]) ** 2;
          peak = Math.max(peak, Math.abs(x[j] - y[j]));
        }
        return { xx, yy, xy, diff, peak };
      };
      const slices = (x, y) =>
        Object.fromEntries(
          [16, 80, 120, 400, 800].map((g) => {
            const stop = cut - g * 16;
            return [
              g,
              {
                hop: dots(x, y, stop - 128, stop),
                block: dots(x, y, stop - 3200, stop),
              },
            ];
          }),
        );
      const rows = [];
      for (const mode of ["original", "noTime", "left", "both", "perBin"]) {
        const session =
          mode === "original"
            ? original
            : await ort.InferenceSession.create("./" + mode + ".onnx", {
                executionProviders: ["wasm"],
              });
        const predict = async (spectrum, visual) => {
          const o = await session.run({ spectrum, visual });
          const out = inverse(o.target.data);
          o.target.dispose();
          return out;
        };
        for (const [i, c] of cases.entries()) {
          const { id, second, x, edit, visual, other } = c;
          const a = await predict(x, visual);
          if (control) {
            const bytes = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
            let s = "";
            for (let j = 0; j < bytes.length; j += 16384)
              s += String.fromCharCode(...bytes.subarray(j, j + 16384));
            await window.raw(mode + id, second, id, btoa(s));
          }
          const base = second * 16000;
          const compare = (y) => dots(a, y, 3840, 28160);
          const row = {
            mode,
            second,
            id,
            ref: compare(refs[id].subarray(base)),
            mix: compare(pcm.subarray(base)),
            interferer: compare(refs[1 - id].subarray(base)),
          };
          if (!i) row.repeat = dots(a, await predict(x, visual), 0, 32000);
          if (mode === "original") c.initial = a;
          row.original = compare(c.initial);
          row.audio = slices(a, await predict(edit, visual));
          if (
            !control &&
            (mode === "original" || mode === "both" || mode === "perBin")
          )
            row.video = slices(a, await predict(x, other));
          rows.push(row);
        }
        await session.release();
        console.log("# " + mode + " complete");
      }
      return { threads, cadence, rows };
    },
    { smoke, control },
  );
  const meta = {
    smoke,
    control,
    cpu: cpus()[0].model,
    chrome: browser.version(),
    os: process.platform,
    separator: sha(original),
    variants: Object.fromEntries(
      Object.entries(variants).map(([k, x]) => [k, sha(x)]),
    ),
    visual: sha(await readFile(web + "dist/models/falcon_visual.onnx")),
    worker: sha(await readFile(web + "dist/infer.js")),
    inputVideo: sha(video),
    inputPcm: refs.map(sha),
  };
  const summary = summarize({ ...result, meta });
  if (control) {
    result.lagScan = {};
    for (const [key, t] of lags) {
      const scores = t.xy.map((v, i) => v / Math.sqrt(t.xx * t.yy[i]));
      const best = scores.reduce(
        (k, v, i) => (Math.abs(v) > Math.abs(scores[k]) ? i : k),
        3840,
      );
      const row = (result.lagScan[key] = {
        samples: best - 3840,
        corr: scores[best],
        zero: scores[3840],
      });
      assert(
        Math.abs(row.zero - summary[key.slice(0, -1)][key.slice(-1)].ref.corr) <
          1e-8,
      );
    }
    console.table(result.lagScan);
  }
  console.log(summary.timing);
  if (!smoke) {
    const label = process.env.LABEL || (control ? "local-control" : "local");
    assert(/^[a-z0-9_-]+$/i.test(label));
    await writeFile(
      new URL("./" + label + ".json", import.meta.url),
      JSON.stringify({ meta, ...result, summary }, null, 2) + "\n",
    );
  }
} finally {
  server.kill();
  await browser?.close();
}
