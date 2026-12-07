import {
  Input,
  BlobSource,
  ALL_FORMATS,
  CanvasSink,
  AudioBufferSink,
} from "mediabunny";
import { windowData, stitch, competitor } from "./dsp.js";
export const abort = () => new DOMException("Stopped", "AbortError");
export class Channel {
  constructor(path) {
    this.worker = new Worker(path, { type: "module" });
    this.worker.onerror = (e) => this.fail(Error(e.message || path));
    this.worker.onmessage = ({ data }) => {
      const op = this.op;
      this.op = null;
      if (data.error) op.reject(Error(data.error));
      else op.resolve(data.result);
    };
  }
  fail(error) {
    this.failed = error;
    this.op?.reject(error);
    this.op = null;
  }
  call(data, transfer = []) {
    if (this.failed) throw this.failed;
    if (this.op) throw Error("Worker busy");
    return new Promise((resolve, reject) => {
      this.op = { resolve, reject };
      this.worker.postMessage(data, transfer);
    });
  }
  close() {
    this.fail(abort());
    this.worker.terminate();
  }
}
export function detect(worker, canvas, at) {
  const { width: w, height: h } = canvas;
  const rgba = canvas.getContext("2d").getImageData(0, 0, w, h).data;
  return worker.call({ rgba, w, h, at }, [rgba.buffer]);
}
let patch;
export function crop(canvas, [x, y, d]) {
  patch ??= new OffscreenCanvas(96, 96).getContext("2d", {
    willReadFrequently: true,
  });
  patch.clearRect(0, 0, 96, 96);
  patch.drawImage(canvas, x - d / 2, y - d / 2, d, d, 0, 0, 96, 96);
  const pixels = patch.getImageData(0, 0, 96, 96).data,
    gray = new Uint8Array(9216);
  for (let i = 0; i < 9216; i++)
    gray[i] = Math.round(
      0.299 * pixels[i * 4] +
        0.587 * pixels[i * 4 + 1] +
        0.114 * pixels[i * 4 + 2],
    );
  return gray;
}
export async function openFile(s, file) {
  const input = (s.input = new Input({
    source: new BlobSource(file),
    formats: ALL_FORMATS,
  }));
  const v = await input.getPrimaryVideoTrack(),
    a = await input.getPrimaryAudioTrack();
  if (!v || !a || !(await v.canDecode()) || !(await a.canDecode()))
    throw Error("codec");
  const duration = await input.computeDuration();
  if (duration - (await input.getFirstTimestamp()) > 1800) throw Error("long");
  const sink = (s.sink = new CanvasSink(v, {
    width: Math.min(
      await v.getDisplayWidth(),
      1280,
      Math.round(
        (960 * (await v.getDisplayWidth())) / (await v.getDisplayHeight()),
      ),
    ),
    poolSize: 3,
  }));
  const parts = [];
  let origin,
    end = 0,
    rate;
  for await (const { buffer, timestamp } of new AudioBufferSink(a).buffers()) {
    s.check();
    origin ??= Math.max(0, timestamp);
    rate ??= buffer.sampleRate;
    if (rate !== buffer.sampleRate) throw Error("codec");
    let start = Math.round((timestamp - origin) * rate);
    if (Math.abs(start - end) <= rate * 0.002) start = end;
    // MP4 edit lists can place AAC priming samples before time zero.
    const trim = Math.max(0, -start);
    if (trim >= buffer.length) continue;
    start += trim;
    if (start + buffer.length > 1801 * rate) throw Error("long");
    const mono = new Float32Array(buffer.length);
    for (let i = 0; i < buffer.numberOfChannels; i++) {
      const x = buffer.getChannelData(i);
      for (let j = 0; j < x.length; j++)
        mono[j] += x[j] / buffer.numberOfChannels;
    }
    parts.push({ start, mono: mono.subarray(trim) });
    end = start + mono.length - trim;
  }
  if (!end) throw Error("codec");
  // AAC decoders also pad the final frame to the codec block length.
  if ((await a.getCodec()) === "aac") {
    const valid = Math.round(((await a.computeDuration()) - origin) * rate);
    if (valid > 0 && end >= valid && end - valid <= 2048) end = valid;
  }
  const n = Math.round((end * 16000) / rate);
  const ctx = new OfflineAudioContext(1, n, 16000),
    src = ctx.createBufferSource();
  src.buffer = ctx.createBuffer(1, end, rate);
  for (const { mono, start } of parts)
    if (start < end) src.buffer.copyToChannel(mono, 0, start);
  parts.length = 0;
  src.connect(ctx.destination);
  src.start();
  s.pcm = (await ctx.startRendering()).getChannelData(0);
  s.origin = origin;
  const frames = (s.frames = []);
  for await (const { timestamp, duration, canvas } of sink.canvases()) {
    s.check();
    const at = Math.round((timestamp - origin) * 16000);
    if (at >= n) break;
    const stop = Math.min(n, at + Math.round(duration * 16000));
    if (stop <= 0) continue;
    const faces = await detect(s.face, canvas, Math.max(0, at));
    s.check();
    frames.push({ at: Math.max(0, at), stop, faces, timestamp });
    s.preview(canvas, faces, Math.max(0, at), n);
  }
  if (!frames.length) throw Error("codec");
  s.face.close();
  for (let i = 0; i < frames.length; i++)
    frames[i].stop = Math.min(
      frames[i].at + 1920,
      frames[i + 1]?.at ?? frames[i].stop,
      n,
    );
}
export async function extract(s, id, first = 0, preview = false) {
  const pcm = s.pcm,
    lo = s.frames[first].at,
    hi = preview ? Math.min(pcm.length, lo + 80000) : pcm.length;
  const offset = preview ? lo : 0,
    out = new Float32Array(hi - offset);
  let i = first,
    points = [],
    pos,
    end,
    last,
    start,
    tail;
  async function emit(final) {
    while (pos < end && (final || pos + 9280 <= end)) {
      const { audio, mouth } = windowData(pcm, 0, points, start, end, pos);
      const other =
        s.enhance &&
        competitor(points, pos - 22720, pos, Math.min(pos + 8000, end));
      const { pred, ms } = await s.infer.call({ audio, mouth, other }, [
        ...(other ? [other.buffer] : []),
        audio.buffer,
        mouth.buffer,
      ]);
      s.check();
      const block = stitch(pred, pos, Math.min(8000, end - pos), tail);
      out.set(block.data, pos - offset);
      tail = block.tail;
      pos += block.data.length;
      s.progress((pos - offset) / out.length, ms);
      while (points.length > 1 && points[1].at < pos - 22720) points.shift();
    }
  }
  for await (const { canvas, timestamp } of s.sink.canvases(
    s.frames[first].timestamp,
  )) {
    s.check();
    const frame = s.frames[i];
    if (!frame || frame.at >= hi) break;
    if (timestamp < frame.timestamp - 0.00001) continue;
    if (Math.abs(timestamp - frame.timestamp) > 0.00001) throw Error("codec");
    i++;
    const target = frame.faces.find((f) => f.id === id);
    if (!target) continue;
    if (last === undefined || frame.at - last > 1920) {
      if (points.length) await emit(true);
      points = [];
      start = pos = frame.at;
      tail = null;
    }
    last = frame.at;
    end = Math.min(hi, frame.stop);
    const point = { at: last, crop: crop(canvas, target.roi) };
    if (s.enhance && frame.faces.length === 2) {
      const other = frame.faces.find((f) => f.id !== id);
      point.otherId = other.id;
      point.other = crop(canvas, other.roi);
    }
    points.push(point);
    await emit(false);
  }
  if (i < s.frames.length && s.frames[i].at < hi) throw Error("codec");
  if (points.length) await emit(true);
  return out;
}
