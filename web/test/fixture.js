import {
  Input,
  BlobSource,
  ALL_FORMATS,
  CanvasSink,
  AudioBufferSink,
} from "mediabunny";
import { detect } from "../src/media.js";
export async function openFile(s, file) {
  const input = new Input({
    source: new BlobSource(file),
    formats: ALL_FORMATS,
  });
  const v = await input.getPrimaryVideoTrack(),
    a = await input.getPrimaryAudioTrack();
  if (!v || !a || !(await v.canDecode()) || !(await a.canDecode()))
    throw Error("codec");
  const duration = await input.computeDuration();
  if (duration - (await input.getFirstTimestamp()) > 1800) throw Error("long");
  const sink = new CanvasSink(v, {
    width: Math.min(
      await v.getDisplayWidth(),
      1280,
      Math.round(
        (960 * (await v.getDisplayWidth())) / (await v.getDisplayHeight()),
      ),
    ),
    poolSize: 3,
  });
  const parts = [];
  let origin,
    end = 0,
    rate;
  for await (const { buffer, timestamp } of new AudioBufferSink(a).buffers()) {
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
  for await (const { timestamp, duration, canvas } of sink.canvases()) {
    const at = Math.round((timestamp - origin) * 16000);
    if (at >= n) break;
    const stop = Math.min(n, at + Math.round(duration * 16000));
    if (stop <= 0) continue;
    const faces = await detect(s.face, canvas, Math.max(0, at));
    s.preview(canvas, faces, Math.max(0, at));
  }
  s.face.close();
  input.dispose();
}
