// Fixed 25 fps replay: compare the same live ONNX windows with and without
// the second mouth track. Exclude off-screen and low-energy reference frames.
import { build } from "esbuild";
import { chromium } from "playwright-core";
import { mkdir, writeFile } from "node:fs/promises";
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
const dir = "../.validation/web";
await mkdir(dir, { recursive: true });
const bundle = await build({
  stdin: {
    contents:
      'export * from "./test/fixture.js";export * from "./test/wav.js";export * from "./src/media.js";export * from "./src/dsp.js"',
    resolveDir: process.cwd(),
  },
  bundle: true,
  format: "esm",
  write: false,
});
const b = await chromium.launch({
  channel: "chrome",
  args: ["--disable-audio-output"],
});
try {
  const p = await b.newPage();
  p.on("console", (m) => console.log(m.text().slice(0, 120)));
  await p.route("**/app.js", (r) =>
    r.fulfill({ body: "", contentType: "text/javascript" }),
  );
  await p.route("**/eval.js", (r) =>
    r.fulfill({
      body: bundle.outputFiles[0].text,
      contentType: "text/javascript",
    }),
  );
  await p.route("**/pair.mkv", (r) =>
    r.fulfill({ path: "../.validation/pair.mkv" }),
  );
  await p.goto(process.env.FALCON_URL || "http://127.0.0.1:8173/");
  await p.exposeFunction("save", async (name, bytes) =>
    writeFile(dir + "/" + name + ".wav", Buffer.from(bytes, "base64")),
  );
  await p.evaluate(
    async ({ hop, guard }) => {
      if (
        !Number.isInteger(hop) ||
        hop < 10 ||
        hop > 34 ||
        ![2, 3].includes(guard)
      )
        throw Error("Expected 10–34 frames and 2 or 3 guard frames");
      const { Channel, openFile, crop, windowData, competitor, stitch, wav } =
        await import("./eval.js");
      const points = [[], []],
        infer = new Channel("infer.js");
      const s = {
        face: new Channel("face.js"),
        preview(canvas, faces, at) {
          const both = faces.map((f) => ({
            id: f.id,
            crop: crop(canvas, f.roi),
          }));
          for (const f of both) {
            const other = both.find((x) => x.id !== f.id);
            points[f.id - 1].push({
              at,
              crop: f.crop,
              other: other?.crop,
              otherId: other?.id,
            });
          }
        },
      };
      await Promise.all([
        s.face.call({ load: true }),
        infer.call({ load: true, camera: true }),
      ]);
      console.log("loaded");
      await openFile(s, await (await fetch("pair.mkv")).blob());
      // Keep the same 68 scored frames regardless of cadence. Only use
      // complete hops and reset context at the gap in the left-hand video.
      let version = 0;
      for (let i = 0; i < 2; i++) {
        const outs = [
          new Float32Array(s.pcm.length),
          new Float32Array(s.pcm.length),
        ];
        for (const [lo, hi] of [
          [0, 64000],
          [96000, 163840],
        ]) {
          const tails = [];
          version++;
          for (let start = lo; start < lo + 68 * 640; start += hop * 640) {
            const base = start + (hop + guard - 50) * 640,
              end = start + (hop + guard) * 640;
            if (end > hi) throw Error("Incomplete test window");
            const track = points[i].filter((f) => f.at >= lo && f.at < end);
            const { mouth, audio } = windowData(
              s.pcm,
              0,
              track,
              lo,
              end,
              base + 22720,
            );
            const other = competitor(track, base, start, start + hop * 640);
            if (!other) throw Error("Fixture needs two continuous face tracks");
            for (let mode = 0; mode < 2; mode++) {
              const { pred } = await infer.call({
                mouth,
                audio,
                other: mode ? other : undefined,
                tag: { version, base },
              });
              const block = stitch(
                pred,
                start,
                hop * 640,
                tails[mode],
                start - base,
              );
              outs[mode].set(block.data, start);
              tails[mode] = block.tail;
            }
          }
        }
        for (let mode = 0; mode < 2; mode++)
          await window.save(
            "live-" + (i + 1) + "-" + mode,
            new Uint8Array(await wav(outs[mode]).arrayBuffer()).toBase64(),
          );
      }
      infer.close();
    },
    {
      hop: Number(process.env.HOP || 22),
      guard: Number(process.env.GUARD || 3),
    },
  );
} finally {
  await b.close();
}
function read(name) {
  const buf = execFileSync("ffmpeg", [
    "-loglevel",
    "error",
    "-i",
    name,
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
  return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
}
const refs = ["falcon", "medium-falcon"].map((name) =>
  read("../.validation/" + name + ".wav"),
);
const dot = (x, y) => x.reduce((a, v, i) => a + v * y[i], 0);
const indices = [];
for (const lo of [0, 96000]) {
  for (let j = lo; j < lo + 2 * 34 * 640; j += 640) {
    if (
      refs.every(
        (x) => dot(x.subarray(j, j + 640), x.subarray(j, j + 640)) > 640 * 1e-5,
      )
    )
      for (let k = j; k < j + 640; k++) indices.push(k);
  }
}
assert(indices.length > 16000);
console.log("overlap seconds", indices.length / 16000);
const subset = (x) => indices.map((j) => x[j]);
const [a, bref] = refs.map(subset);
for (let id = 1; id <= 2; id++) {
  const [t, u] = id === 1 ? [a, bref] : [bref, a];
  const tt = dot(t, t),
    uu = dot(u, u),
    tu = dot(t, u),
    det = tt * uu - tu * tu;
  for (let mode = 0; mode < 2; mode++) {
    const y = subset(read(dir + "/live-" + id + "-" + mode + ".wav"));
    const ty = dot(t, y),
      uy = dot(u, y),
      yy = dot(y, y);
    const target = (ty * uu - uy * tu) / det,
      interferer = (uy * tt - ty * tu) / det;
    console.log({
      id,
      mode,
      target,
      interferer,
      correlation: ty / Math.sqrt(yy * tt),
      interferenceRatioDb: 20 * Math.log10(Math.abs(interferer / target)),
    });
  }
}
