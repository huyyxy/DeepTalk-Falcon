import FFT from "fft.js";
const fft = new FFT(256);
const win = Float32Array.from(
  { length: 256 },
  (_, i) => 0.5 - 0.5 * Math.cos((Math.PI * i) / 128),
);
export function spectrum(x) {
  const stride = 251 * 129,
    s = new Float32Array(3 * stride);
  const a = new Float64Array(256),
    z = fft.createComplexArray();
  for (let i = 0; i < 251; i++) {
    for (let k = 0; k < 256; k++) {
      let t = Math.abs(i * 128 + k - 128);
      a[k] = Math.fround(x[t < 32000 ? t : 63998 - t] * win[k]);
    }
    fft.realTransform(z, a);
    for (let k = 0; k < 129; k++) {
      const j = i * 129 + k;
      s[j] = z[k * 2];
      s[j + stride] = z[k * 2 + 1];
      s[j + 2 * stride] = Math.sqrt(s[j] ** 2 + s[j + stride] ** 2 + 2 ** -23);
    }
  }
  return s;
}
export function inverse(y) {
  const n = y.length / 258,
    z = fft.createComplexArray(),
    t = fft.createComplexArray();
  const out = new Float32Array(32000);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 129; k++) {
      z[2 * k] = y[i * 129 + k];
      z[2 * k + 1] = y[(i + n) * 129 + k];
    }
    fft.completeSpectrum(z);
    fft.inverseTransform(t, z);
    for (let k = 0; k < 256; k++) {
      const j = i * 128 + k - 128;
      if (j >= 0 && j < 32000)
        out[j] +=
          (t[2 * k] * win[k]) / (win[k] ** 2 + win[(k + 128) % 256] ** 2);
    }
  }
  if (!out.every(Number.isFinite)) throw Error("Invalid ONNX output");
  return out;
}
export function mouths(points, base) {
  if (!points.length) throw Error("Missing mouth frames");
  const x = new Float32Array(50 * 88 * 88);
  let k = 0,
    j = 0;
  for (let i = 0; i < 50; i++) {
    const center = base + i * 640 + 320;
    while (
      k + 1 < points.length &&
      points[k + 1].at - center < center - points[k].at
    )
      k++;
    const crop = points[k].crop;
    for (let r = 4; r < 92; r++)
      for (let c = 4; c < 92; c++)
        x[j++] = (crop[r * 96 + c] / 255 - 0.421) / 0.165;
  }
  return x;
}
export function windowData(pcm, origin, points, start, end, pos) {
  const base = pos - 22720,
    audio = new Float32Array(32000),
    lo = Math.max(origin, start, base);
  audio.set(
    pcm.subarray(lo - origin, Math.min(pos + 9280, end) - origin),
    lo - base,
  );
  return { audio, mouth: mouths(points, base) };
}
export function stitch(pred, start, n, tail, offset = 22720) {
  const data = pred.slice(offset, offset + n);
  if (tail)
    for (let i = 0; i < Math.min(320, n); i++)
      data[i] += (tail[i] - data[i]) * (1 - i / 319);
  return { start, data, tail: pred.slice(offset + n, offset + n + 320) };
}
export function wav(pcm) {
  const buf = new ArrayBuffer(44 + pcm.length * 2),
    v = new DataView(buf);
  const str = (i, s) =>
    [...s].forEach((c, j) => v.setUint8(i + j, c.charCodeAt(0)));
  str(0, "RIFF");
  v.setUint32(4, buf.byteLength - 8, true);
  str(8, "WAVEfmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, 16000, true);
  v.setUint32(28, 32000, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, pcm.length * 2, true);
  pcm.forEach((x, i) =>
    v.setInt16(
      44 + i * 2,
      Math.round(Math.max(-1, Math.min(1, x)) * 32767),
      true,
    ),
  );
  return new Blob([buf], { type: "audio/wav" });
}

// Only accept one continuous competing track covering the output interval.
// Never bridge an identity change or fill in a missing competitor with another face.
export function competitor(points, base, from, to) {
  const span = points.filter((p) => p.at >= from - 640 && p.at < to);
  if (span.length < 3 || span[0].at > from + 2400 || span.at(-1).at < to - 2400)
    return;
  const id = span[0].otherId;
  if (
    !id ||
    !span.every(
      (p, i) =>
        p.otherId === id && p.other && (!i || p.at - span[i - 1].at <= 2400),
    )
  )
    return;
  const first = points.indexOf(span[0]);
  let i = first;
  while (
    i > 0 &&
    points[i - 1].otherId === id &&
    points[i - 1].other &&
    points[i].at - points[i - 1].at <= 2400
  )
    i--;
  let end = first + span.length;
  while (
    end < points.length &&
    points[end].at < base + 32000 &&
    points[end].otherId === id &&
    points[end].other &&
    points[end].at - points[end - 1].at <= 2400
  )
    end++;
  const track = points.slice(i, end);
  return mouths(
    track.map((p) => ({ at: p.at, crop: p.other })),
    base,
  );
}

// Suppress bins that both estimates claim, retaining the selected phase.
// The gain is bounded, and the mixture is never used as output.
export function suppress(target, other, mix) {
  const n = 129 * 251,
    stride = 129 * 252;
  let a = 0,
    b = 0;
  for (let i = 0; i < n; i++) {
    a += target[i] ** 2 + target[i + stride] ** 2;
    b += other[i] ** 2 + other[i + stride] ** 2;
  }
  // Give the stronger estimate more protection when predictions disagree.
  const strength = Math.min(1, Math.max(0, (b / (a + b + 1e-12) - 0.22) * 2.5));
  if (!strength) return;
  for (let i = 0; i < n; i++) {
    const energy = target[i] ** 2 + target[i + stride] ** 2;
    const residual =
      (mix[i] - other[i]) ** 2 + (mix[i + n] - other[i + stride]) ** 2;
    const ratio = Math.sqrt((residual + 1e-9) / (energy + 1e-9));
    const gain = 1 - strength * (1 - Math.min(1, Math.max(0.12, 1.2 * ratio)));
    target[i] *= gain;
    target[i + stride] *= gain;
  }
}
