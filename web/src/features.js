// Falcon Small has one 5-frame temporal convolution followed by a framewise
// ResNet. A feature is reusable only when all five source crops are identical.
const size = 88 * 88;
export async function encode(mouth, cache, tag, run) {
  const shift =
    tag && cache?.tag && tag.version === cache.tag.version
      ? (tag.base - cache.tag.base) / 640
      : NaN;
  let overlap =
    Number.isInteger(shift) && shift > 0 && shift < 42 ? 50 - shift : 0;
  if (overlap) {
    const prev = cache.mouth;
    for (let j = 0; j < overlap * size; j++) {
      if (prev[j + shift * size] !== mouth[j]) {
        overlap = Math.floor(j / size);
        break;
      }
    }
  }
  if (overlap <= 8)
    return { mouth, tag, features: await run(mouth), frames: 50 };
  // Pack the first four frames (left padding + two neighbours) and the
  // changed suffix with its four-frame halo. Discard both internal seams.
  const frames = 4 + 50 - (overlap - 4);
  const packed = new Float32Array(frames * size);
  packed.set(mouth.subarray(0, 4 * size));
  packed.set(mouth.subarray((overlap - 4) * size), 4 * size);
  const fresh = await run(packed);
  const features = new Float32Array(512 * 50);
  for (let i = 0; i < 512; i++) {
    const p = i * 50,
      q = i * frames;
    features.set(fresh.subarray(q, q + 2), p);
    features.set(
      cache.features.subarray(p + shift + 2, p + shift + overlap - 2),
      p + 2,
    );
    features.set(fresh.subarray(q + 6, q + frames), p + overlap - 2);
  }
  return { mouth, tag, features, frames };
}

// Temporal zero padding must happen after mouth normalization.
export function stackFrames(x) {
  const n = x.length / size;
  const out = new Float32Array(5 * x.length);
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - 2),
      hi = Math.min(n, i + 3);
    out.set(x.subarray(lo * size, hi * size), (5 * i + 2 + lo - i) * size);
  }
  return out;
}
