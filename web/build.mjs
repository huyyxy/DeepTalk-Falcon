import { spatialVisual } from "./visual.mjs";
import { writeFile } from "node:fs/promises";
import { build } from "esbuild";
import { mkdir, copyFile, cp, readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
const dir = "dist/";
await mkdir(dir + "models", { recursive: true });
await cp("native/runtime", dir + "runtime", { recursive: true });
await cp("notices", dir + "notices", { recursive: true });
const manifest = JSON.parse(await readFile("../weights/manifest.json"));
for (const m of [
  ...manifest.models,
  {
    file: "Pikachu",
    sha256: "5037ba1f49905b783a1c973d5d58b834a645922cc2814c8e3ca630a38dc24431",
  },
]) {
  const file = "../weights/" + m.file;
  if (
    createHash("sha256")
      .update(await readFile(file))
      .digest("hex") !== m.sha256
  )
    throw Error("Invalid model " + file);
  const output = dir + "models/" + m.file;
  if (m.file === "falcon_visual.onnx")
    await writeFile(output, spatialVisual(await readFile(file)));
  else await copyFile(file, output);
}

for (const f of [
  "ort.wasm.min.mjs",
  "ort.webgpu.min.mjs",
  "ort-wasm-simd-threaded.asyncify.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
])
  await copyFile(
    "node_modules/onnxruntime-web/dist/" + f,
    dir + "runtime/" + f,
  );
for (const f of [
  "index.html",
  "style.css",
  "pcm-worklet.js",
  "start.js",
  "isolation.js",
])
  await copyFile("src/" + f, dir + f);
await build({
  entryPoints: ["src/app.js", "src/face.js", "src/infer.js"],
  bundle: true,
  format: "esm",
  target: "es2022",
  outdir: dir,
  external: ["./runtime/*.mjs"],
});
