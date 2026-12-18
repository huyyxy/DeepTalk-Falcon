import { crop, detect } from "./media.js";
import { windowData, stitch, competitor } from "./dsp.js";

const MAX_FACE_GAP = 4800; // 300 ms at 16 kHz

// Use the current frame size even if the camera rotates or changes mode.
export function drawCameraFrame(canvas, source) {
  const width = source.displayWidth ?? source.videoWidth;
  const height = source.displayHeight ?? source.videoHeight;
  if (!width || !height) return false;
  const w = Math.min(width, 720);
  const h = Math.max(1, Math.round((w * height) / width));
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  canvas
    .getContext("2d", { willReadFrequently: true })
    .drawImage(source, 0, 0, w, h);
  return true;
}

export class Live {
  constructor(s, video) {
    this.s = s;
    this.video = video;
    this.nodes = new Set();
    this.skips = 0;
    this.version = 0;
    this.ctx = new AudioContext({ sampleRate: 16000 });
    this.ctx.resume();
    this.end = 0;
    this.hop = 16;
    this.underruns = 0;
    this.slowCount = 0;
    this.ring = new Float32Array(2 * 64000);
    this.audio = new Float32Array(0);
  }
  async start() {
    const { s, ctx, video } = this;
    s.onStage?.("warmup");
    // Calibrate before the first selection instead of underrunning two
    // blocks while a slower CPU discovers its sustainable cadence.
    const probe = {
      mouth: new Float32Array(50 * 88 * 88),
      audio: new Float32Array(32000),
    };
    await s.infer.call({ ...probe, tag: { version: -1, base: 0 } });
    s.check();
    const { ms, gpu } = await s.infer.call({
      ...probe,
      tag: { version: -1, base: 6400 },
    });
    s.check();
    s.gpu = gpu;
    this.warmMs = ms;
    this.normalHop = Math.min(
      32,
      Math.max(10, 2 * Math.ceil((ms * 1.2 + 15) / 80)),
    );
    this.dualHop = Math.min(
      34,
      Math.max(18, 2 * Math.ceil((ms * 2.4 + 25) / 80)),
    );
    s.onStage?.("camera");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        frameRate: { ideal: 25 },
        // Prefer native modes over browser cropping, allowing fallback.
        advanced: [{ resizeMode: "none" }],
      },
      audio: { channelCount: 1, echoCancellation: true },
    });
    if (this.closed) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    this.stream = stream;
    for (const track of stream.getTracks())
      track.onended = () => s.fail(Error("device"));
    video.srcObject = stream;
    await video.play();
    await ctx.audioWorklet.addModule("./pcm-worklet.js");
    s.check();
    const mic = ctx.createMediaStreamSource(stream);
    if (typeof ctx.createAnalyser === "function") {
      this.inAnalyser = ctx.createAnalyser();
      this.inAnalyser.fftSize = 512;
      this.inAnalyser.smoothingTimeConstant = 0.65;
      mic.connect(this.inAnalyser);

      this.outAnalyser = ctx.createAnalyser();
      this.outAnalyser.fftSize = 512;
      this.outAnalyser.smoothingTimeConstant = 0.65;
      this.outAnalyser.connect(ctx.destination);
    }
    const node = (this.node = new AudioWorkletNode(ctx, "pcm-capture", {
      channelCount: 1,
      channelCountMode: "explicit",
    }));
    node.port.onmessage = ({ data }) => {
      if (!this.closed) this.receive(data);
    };
    mic.connect(node).connect(ctx.destination);
    // Some devices report running even when the audio hardware clock stalls.
    let last = ctx.currentTime;
    this.watchdog = setInterval(() => {
      if (document.visibilityState === "visible" && ctx.currentTime === last) {
        this.stopPlayer();
        s.fail(Error("clockStopped"));
      }
      last = ctx.currentTime;
    }, 3000);
    // Keep the last displayed frame immutable during a click. While the worker
    // is busy keep just the newest pending frame, not a queue of old images.
    const pool = Array.from({ length: 3 }, () => new OffscreenCanvas(1, 1));
    let pending,
      tracking = false;
    const track = async () => {
      if (tracking || !pending || this.closed) return;
      tracking = true;
      const { canvas, at } = pending;
      pending = null;
      try {
        const faces = await detect(s.face, canvas, at);
        s.check();
        if (this.latest) pool.push(this.latest.canvas);
        this.latest = { canvas, at, faces };
        this.lastDelivery = this.end;
        this.follow(
          faces.find((f) => f.id === this.id),
          at,
          canvas,
        );
        s.preview(canvas, faces);
      } catch (e) {
        s.fail(e);
      } finally {
        tracking = false;
        track();
      }
    };
    const capture = (source) => {
      const canvas = pending?.canvas ?? pool.pop();
      if (!drawCameraFrame(canvas, source)) {
        if (!pending) pool.push(canvas);
        return;
      }
      pending = { canvas, at: Math.round(ctx.currentTime * 16000) };
      track();
    };
    // Read the capture clock independently of screen repaint cadence where
    // the browser exposes raw video frames to the main thread.
    if (typeof MediaStreamTrackProcessor === "function") {
      const processor = new MediaStreamTrackProcessor({
        track: stream.getVideoTracks()[0],
        maxBufferSize: 1,
      });
      this.reader = processor.readable.getReader();
      const read = async () => {
        while (!this.closed) {
          const { value, done } = await this.reader.read();
          if (done) {
            if (!this.closed) throw Error("device");
            return;
          }
          try {
            if (!this.closed) capture(value);
          } finally {
            value.close();
          }
        }
      };
      read().catch((e) => s.fail(e));
    } else {
      const frame = () => {
        if (this.closed) return;
        try {
          capture(video);
          this.callback = video.requestVideoFrameCallback(frame);
        } catch (e) {
          s.fail(e);
        }
      };
      this.callback = video.requestVideoFrameCallback(frame);
    }
  }
  stopPlayer() {
    for (const n of this.nodes) n.stop();
    this.nodes.clear();
    this.nextTime = 0;
  }
  reset(at) {
    this.version++;
    this.stopPlayer();
    this.startAt = this.pos = at;
    this.points = [];
    this.tail = null;
    this.streak = 0;
    this.missing = false;
    this.dual = false;
    this.dominant = false;
    this.seen = undefined;
    this.slowCount = 0;
    // Shorter blocks put more samples near the model's right boundary.
    // Keep the established minimum with competing faces. Decide on reset
    // so transient detections cannot change the playback cadence mid-block.
    const minimum = this.latest?.faces?.length > 1 ? 16 : 10;
    this.hop = this.s.enhance
      ? this.dualHop || 34
      : Math.max(minimum, this.normalHop || 16);
  }
  select(id) {
    this.id = id;
    this.lost = false;
    this.reset(Math.max(this.end, this.latest?.at || 0));
    if (id) {
      const { faces, at, canvas } = this.latest;
      this.follow(
        faces.find((f) => f.id === id),
        at,
        canvas,
      );
    }
  }
  lose(at) {
    if (this.lost) return;
    this.lost = true;
    this.reset(at);
    this.s.state();
  }
  follow(face, at, canvas) {
    if (!this.id) return;
    // Distinguish a late verified observation from an actual missing face.
    const tolerance = face && !this.missing ? MAX_FACE_GAP : 2400;
    if (this.seen !== undefined && at - this.seen > tolerance) this.lose(at);
    this.missing = !face;
    if (!face) {
      this.streak = 0;
      if (this.seen === undefined) this.lose(at);
      return;
    }
    // A burst of old detections can be closely spaced but far behind audio.
    if (
      (this.lost || this.seen === undefined) &&
      this.end - at > MAX_FACE_GAP
    ) {
      this.lose(this.end);
      this.streak = 0;
      return;
    }
    if (this.lost) {
      if (at - this.seen > tolerance) this.streak = 0;
      this.seen = at;
      if (++this.streak < 3) return;
      this.lost = false;
      this.reset(at);
      this.s.state();
    }
    this.seen = at;
    const point = { at, crop: crop(canvas, face.roi) };
    if (this.s.enhance && this.latest.faces.length === 2) {
      const other = this.latest.faces.find((f) => f.id !== face.id);
      if (other) {
        point.otherId = other.id;
        point.other = crop(canvas, other.roi);
      }
    }
    this.points.push(point);
    while (this.points.length > 1 && this.points[1].at < at - 56000)
      this.points.shift();
    this.pump();
  }
  receive({ start, samples }) {
    if (this.end && this.end !== start) {
      this.audio = new Float32Array(0);
      this.reset(start);
    }
    // Mirror each packet so the most recent four seconds are contiguous
    // even when the write pointer wraps. Do not copy four seconds per packet.
    const cap = 64000,
      offset = start % cap;
    const split = Math.min(cap - offset, samples.length);
    for (const base of [0, cap]) {
      this.ring.set(samples.subarray(0, split), base + offset);
      if (split < samples.length) this.ring.set(samples.subarray(split), base);
    }
    const n = Math.min(cap, this.audio.length + samples.length);
    const end = cap + ((start + samples.length) % cap);
    this.audio = this.ring.subarray(end - n, end);
    this.end = start + samples.length;
    if (
      this.id &&
      this.seen !== undefined &&
      this.end - this.seen > 5600 &&
      (this.missing ||
        this.end - this.lastDelivery > 4800 ||
        this.end - this.seen > 8800)
    )
      this.lose(this.end);
    this.pump();
  }
  async pump() {
    if (
      this.busy ||
      this.closed ||
      !this.id ||
      this.lost ||
      !this.points.length
    )
      return;
    const until = Math.min(this.end, this.seen + 640);
    const hop = this.hop * 640,
      guard = this.s.enhance ? 1920 : 1280;
    if (until - this.pos < hop + guard) return;
    this.busy = true;
    const version = this.version;
    try {
      // Keep a bounded latency if the worker cannot keep up. Drop complete
      // hops only, retaining a full new context without splicing across a gap.
      const pending = Math.floor((until - this.pos - guard) / hop);
      if (pending > 1) {
        this.skips += pending - 1;
        this.pos += hop * (pending - 1);
        this.tail = null;
      }
      const start = this.pos,
        base = start + hop + guard - 32000;
      const { audio, mouth } = windowData(
        this.audio,
        this.end - this.audio.length,
        this.points,
        this.startAt,
        this.end,
        base + 22720,
      );
      const other =
        this.s.enhance && competitor(this.points, base, start, start + hop);
      this.pos += hop;
      const { pred, ms, dual, gpu } = await this.s.infer.call(
        { audio, mouth, other, tag: { version, base } },
        [audio.buffer, mouth.buffer, ...(other ? [other.buffer] : [])],
      );
      if (this.closed || this.version !== version) return;
      this.s.gpu = gpu;
      this.dual = dual;
      this.dominant = !!other && !dual;
      this.period = hop / 16;
      const limit = this.s.enhance ? 34 : 32;
      if (this.hop < limit) {
        this.slowCount = ms > this.period * 0.98 ? this.slowCount + 1 : 0;
        if (this.slowCount >= 2) {
          this.hop = Math.min(
            limit,
            Math.max(this.hop + 2, 2 * Math.ceil(ms / 75)),
          );
          if (this.s.enhance) this.dualHop = this.hop;
          else this.normalHop = this.hop;
          this.slowCount = 0;
        }
      }
      const block = stitch(pred, start, hop, this.tail, start - base);
      this.tail = block.tail;
      this.s.output(
        block,
        ms,
        this.skips,
        Math.round(1000 * (this.ctx.currentTime - start / 16000)),
      );
    } catch (e) {
      this.s.fail(e);
    } finally {
      this.busy = false;
      this.pump();
    }
  }
  play(pcm) {
    const ctx = this.ctx;
    if (this.nextTime > ctx.currentTime + 2) this.stopPlayer();
    const source = ctx.createBufferSource();
    source.buffer = ctx.createBuffer(1, pcm.length, 16000);
    source.buffer.copyToChannel(pcm, 0);
    source.connect(this.outAnalyser || ctx.destination);
    this.nodes.add(source);
    source.onended = () => this.nodes.delete(source);
    if (!this.nextTime || this.nextTime < ctx.currentTime + 0.005) {
      if (this.nextTime) this.underruns++;
      // A dominant first block can be one separator pass cheaper than
      // the next one. Reserve that time without delaying every block.
      const reserve =
        this.s.enhance && !this.dual ? (this.warmMs || 0) / 1000 : 0;
      const jitter =
        (this.s.enhance ? 0.16 : 0.18) +
        0.06 * this.underruns +
        Math.max(0, this.s.ms - 500) * 0.00025;
      this.nextTime = ctx.currentTime + Math.min(0.4, jitter) + reserve;
    }
    this.s.delay += Math.round((this.nextTime - ctx.currentTime) * 1000);
    source.start(this.nextTime);
    this.nextTime += pcm.length / 16000;
  }
  close() {
    this.closed = true;
    this.stopPlayer();
    if (this.callback) this.video.cancelVideoFrameCallback(this.callback);
    clearInterval(this.watchdog);
    this.reader?.cancel().catch(() => {});
    this.node?.disconnect();
    this.inAnalyser?.disconnect();
    this.outAnalyser?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.video.srcObject = null;
    this.ctx.close();
  }
}
