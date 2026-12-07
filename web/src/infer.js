import * as ort from "./runtime/ort.wasm.min.mjs";
import { encode, stackFrames } from "./features.js";
import { spectrum, inverse, suppress } from "./dsp.js";
let visual, separator, gpu, otherCache;
const threads = self.crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 1)
  : 1;
ort.env.wasm.numThreads = threads;
ort.env.wasm.wasmPaths = new URL("./runtime/", import.meta.url).href;
const model = "./models/falcon_visual.onnx";
const cpuVisual = () =>
  ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
async function load({ camera }) {
  const create = (name) =>
    ort.InferenceSession.create("./models/falcon_" + name + ".onnx", {
      executionProviders: ["wasm"],
    });
  if (camera && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter && !adapter.info?.isFallbackAdapter) {
        const runtime = await import("./runtime/ort.webgpu.min.mjs");
        runtime.env.wasm.numThreads = 1;
        runtime.env.wasm.wasmPaths = ort.env.wasm.wasmPaths;
        visual = await runtime.InferenceSession.create(model, {
          executionProviders: ["webgpu", "wasm"],
        });
        gpu = runtime;
      }
    } catch (e) {
      console.warn("WebGPU initialization failed", e);
    }
  }
  if (!visual) visual = await cpuVisual();
  separator = await create("separator");
  return threads;
}
let cache;
const tensor = (data, dims) => new ort.Tensor("float32", data, dims);
async function features(x) {
  const data = stackFrames(x),
    dims = [x.length / (88 * 88), 5, 88, 88];
  if (gpu) {
    try {
      const { visual: v } = await visual.run({
        mouth: new gpu.Tensor("float32", data, dims),
      });
      if (!v.data.every(Number.isFinite))
        throw Error("Non-finite visual features");
      return v.data;
    } catch (e) {
      console.warn("Switching visual inference to WASM", e);
      gpu = null;
      await visual.release().catch(() => {});
      visual = await cpuVisual();
    }
  }
  return (await visual.run({ mouth: tensor(data, dims) })).visual.data;
}
async function run({ mouth, audio, other, tag }) {
  const start = performance.now();
  const mix = spectrum(audio);
  const spec = tensor(mix, [1, 3, 251, 129]);
  const separate = async (v) =>
    (await separator.run({ visual: tensor(v, [1, 512, 50]), spectrum: spec }))
      .target.data;
  const current = await encode(mouth, cache, tag, features);
  cache = tag ? current : null;
  const y = await separate(current.features);
  // Avoid a second expensive pass when the selected voice already
  // accounts for most of the window. Ambiguous windows use both mouths.
  let dual = false;
  if (other) {
    let total = 0,
      selected = 0;
    for (let i = 0; i < 129 * 251; i++) {
      total += mix[i] ** 2 + mix[i + 129 * 251] ** 2;
      selected += y[i] ** 2 + y[i + 129 * 252] ** 2;
    }
    if (total > 1e-7 && selected < 0.8 * total) {
      const second = await encode(other, otherCache, tag, features);
      otherCache = tag ? second : null;
      suppress(y, await separate(second.features), mix);
      dual = true;
    }
  }
  return {
    gpu: !!gpu,
    pred: inverse(y),
    dual,
    ms: Math.round(performance.now() - start),
    frames: current.frames,
  };
}
self.onmessage = async ({ data }) => {
  try {
    const result = await (data.load ? load(data) : run(data));
    self.postMessage({ result }, result.pred ? [result.pred.buffer] : []);
  } catch (e) {
    self.postMessage({ error: String(e) });
  }
};
