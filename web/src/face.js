import create from "./runtime/inspireface.mjs";
import { fetchBytes } from "./media.js";
let sdk,
  pixels,
  capacity = 0,
  length,
  next = 1;
const history = new Map();
const report = (stage, loaded = 0, total = 0) =>
  self.postMessage({ progress: { key: "face", stage, loaded, total } });

async function init() {
  report("download", 0, 0);
  const [instance, bytes] = await Promise.all([
    create(),
    fetchBytes(
      "./models/Pikachu",
      (loaded, total) => report("download", loaded, total),
      16783360,
    ),
  ]);
  sdk = instance;
  report("init", bytes.byteLength, bytes.byteLength);
  sdk.FS.writeFile("/Pikachu", bytes);
  if (sdk._initialize() || !(length = sdk._featureLength()))
    throw Error("InspireFace initialization failed");
  report("ready", bytes.byteLength, bytes.byteLength);
}
function normalize(x) {
  const norm = Math.sqrt(x.reduce((s, v) => s + v * v, 0));
  return norm > 1e-6 ? x.map((v) => v / norm) : null;
}
// A short-lived appearance check avoids repeated embedding inference on
// near-identical consecutive frames. Compare to the last verified patch,
// never chain unverified updates. Ignore mouth motion in the lower face.
function patch(rgba, w, box) {
  const [x, y, r, b] = box;
  const out = new Uint8Array(12 * 8);
  for (let j = 0; j < 8; j++)
    for (let i = 0; i < 12; i++) {
      const col = Math.floor(x + (r - x) * (0.125 + i / 16));
      const row = Math.floor(y + (b - y) * (0.125 + j / 16));
      out[j * 12 + i] = rgba[(w * row + col) * 4 + 1];
    }
  return out;
}
function stable(p, native, at, thumbnail) {
  if (p.native !== native || at - p.verified > 2880 || at - p.at > 1920)
    return false;
  let delta = 0;
  for (let i = 0; i < thumbnail.length; i++)
    delta += Math.abs(thumbnail[i] - p.patch[i]);
  return delta < 9 * thumbnail.length;
}
function detect({ rgba, w, h, at }) {
  if (rgba.length > capacity) {
    if (pixels) sdk._freePixels(pixels);
    capacity = rgba.length;
    pixels = sdk._allocatePixels(capacity);
  }
  sdk.HEAPU8.set(rgba, pixels);
  const count = sdk._detect(pixels, w, h);
  if (count < 0) throw Error("Face tracking failed");
  for (const [id, p] of history) if (at - p.at > 960000) history.delete(id);
  const rows = [];
  for (let i = 0; i < count; i++) {
    const offset = sdk._detections() / 4 + i * 9;
    const [native, l, t, r, b, x1, y1, x2, y2] = sdk.HEAPF32.slice(
      offset,
      offset + 9,
    );
    const box = [
      Math.max(0, l),
      Math.max(0, t),
      Math.min(r, w),
      Math.min(b, h),
    ];
    const width = Math.hypot(x1 - x2, y1 - y2),
      x = (x1 + x2) / 2,
      y = (y1 + y2) / 2;
    if (
      !(
        r - l >= 24 &&
        b - t >= 24 &&
        x > box[0] &&
        x < box[2] &&
        y > box[1] &&
        y < box[3] &&
        width > 5 &&
        width < 0.85 * (r - l)
      )
    )
      continue;
    let min = 255,
      max = 0;
    for (let v = box[1]; v < box[3]; v += 4)
      for (let u = box[0]; u < box[2]; u += 4) {
        const a = rgba[(v * w + u) * 4 + 1];
        min = Math.min(min, a);
        max = Math.max(max, a);
      }
    if (max - min < 8) continue;
    const thumbnail = patch(rgba, w, box);
    const prior = Array.from(history.values()).find((p) =>
      stable(p, native, at, thumbnail),
    );
    const ptr = prior ? 0 : sdk._embedding(i) / 4;
    const feature = prior
      ? prior.feature
      : ptr && normalize(sdk.HEAPF32.slice(ptr, ptr + length));
    if (!feature) continue;
    const matches = [];
    for (const p of history.values()) {
      const same = p.native === native && at - p.at <= 1920;
      const score = p.feature.reduce((s, v, j) => s + v * feature[j], 0);
      if (score >= (same ? 0.4 : 0.55))
        matches.push({ p, score: score + (same ? 0.08 : 0) });
    }
    matches.sort((a, b) => b.score - a.score);
    const best =
      matches.length === 1 ||
      (matches.length > 1 && matches[0].score - matches[1].score > 0.04)
        ? matches[0]
        : null;
    rows.push({
      thumbnail,
      prior,
      native,
      box,
      feature,
      roi: [
        x,
        y,
        Math.min(1.1 * (r - l), Math.max(0.5 * (r - l), 2.13 * width)),
      ],
      best,
    });
  }
  const used = new Set();
  return rows
    .sort((a, b) => (b.best?.score || 0) - (a.best?.score || 0))
    .map(({ native, box, feature, roi, best, thumbnail, prior }) => {
      const p = best && !used.has(best.p.id) ? best.p : { id: next++ };
      used.add(p.id);
      if (native === p.native && at - p.at <= 1920)
        roi = roi.map(
          (v, k) =>
            v +
            (p.roi[k] - v) * Math.exp(-(at - p.at) / (k === 2 ? 3520 : 1040)),
        );
      if (p.feature)
        feature = normalize(
          feature.map((v, k) => 0.95 * p.feature[k] + 0.05 * v),
        );
      history.set(p.id, {
        id: p.id,
        native,
        feature,
        roi,
        at,
        verified: prior ? prior.verified : at,
        patch: prior ? prior.patch : thumbnail,
      });
      return { id: p.id, roi, box };
    });
}
self.onmessage = async ({ data }) => {
  try {
    self.postMessage({
      result: data.load ? await init() : detect(data),
    });
  } catch (e) {
    self.postMessage({ error: String(e) });
  }
};
