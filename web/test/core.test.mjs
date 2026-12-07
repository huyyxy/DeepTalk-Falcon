import { wav } from "./wav.js";
import test from "node:test";
import assert from "node:assert/strict";
import { spectrum, inverse, mouths, windowData, stitch } from "../src/dsp.js";
import { Live } from "../src/live.js";

test("reflect padding and Hann overlap-add reconstruct all 32000 samples", () => {
  const x = Float32Array.from(
    { length: 32000 },
    (_, i) => ((i * 193) % 4093) / 2048 - 1,
  );
  const spec = spectrum(x);
  assert.equal(spec.length, 3 * 251 * 129);
  const y = inverse(spec.subarray(0, 2 * 251 * 129));
  assert(y.every((v, i) => Math.abs(v - x[i]) < 2e-6));
});
test("25 fps slots use the nearest timestamp, earlier on ties, trim four pixels", () => {
  const pts = [0, 640, 1280].map((at, i) => ({
    at,
    crop: new Uint8Array(9216).fill(100 * i),
  }));
  pts[0].crop[4 * 96 + 4] = 255;
  const x = mouths(pts, 0);
  assert.equal(x.length, 50 * 88 * 88);
  assert(Math.abs(x[0] - (1 - 0.421) / 0.165) < 1e-5);
  const half = mouths(pts, 320);
  assert(Math.abs(half[0] - (100 / 255 - 0.421) / 0.165) < 1e-5);
});
test("selection boundary zeroes context and crossfade respects partial tails", () => {
  const x = new Float32Array(40000).fill(0.3);
  const { audio } = windowData(
    x,
    0,
    [{ at: 24000, crop: new Uint8Array(9216) }],
    24000,
    24020,
    24000,
  );
  assert.equal(audio.filter(Boolean).length, 20);
  const y = stitch(audio, 24000, 20, new Float32Array(320));
  assert.equal(y.data.length, 20);
  assert.equal(y.data[0], 0);
});
test("PCM16 clipping and header", async () => {
  const d = new DataView(await wav(new Float32Array([-2, 0, 2])).arrayBuffer());
  assert.equal(d.getUint32(40, true), 6);
  assert.equal(d.getUint32(24, true), 16000);
  assert.equal(d.getInt16(44, true), -32767);
  assert.equal(d.getInt16(48, true), 32767);
});
test("A to B to A discards in-flight audio and stops scheduled playback", async () => {
  let release,
    stopped = false;
  const live = Object.create(Live.prototype);
  Object.assign(live, {
    id: 1,
    version: 1,
    points: [{ at: 0, crop: new Uint8Array(9216) }],
    startAt: 0,
    pos: 0,
    hop: 16,
    end: 12800,
    seen: 12800,
    audio: new Float32Array(12800),
    nodes: new Set([
      {
        stop() {
          stopped = true;
        },
      },
    ]),
    s: {
      infer: { call: () => new Promise((r) => (release = r)) },
      output: () => assert.fail("stale output"),
      fail: (e) => {
        throw e;
      },
    },
  });
  const job = live.pump();
  live.reset(9600);
  live.id = 2;
  live.reset(10000);
  live.id = 1;
  release({ pred: new Float32Array(32000) });
  await job;
  assert(stopped);
  assert.equal(live.tail, null);
});

import { encode, stackFrames } from "../src/features.js";
import { competitor, suppress } from "../src/dsp.js";
test("cached features preserve both padded edges and recompute a changed boundary", async () => {
  const size = 88 * 88;
  function data(offset) {
    const m = new Float32Array(size * 50);
    for (let i = 0; i < 50; i++) m[i * size] = i + offset + 1;
    return m;
  }
  const run = (x) => {
    const n = x.length / size;
    return Float32Array.from({ length: 512 * n }, (_, j) => {
      const k = j % n;
      let sum = Math.floor(j / n);
      for (let d = -2; d <= 2; d++) sum += (x[(k + d) * size] || 0) * (d + 3);
      return sum;
    });
  };
  const prev = await encode(data(0), null, { version: 1, base: 0 }, run);
  for (const shift of [10, 12, 16, 18, 20, 34]) {
    const m = data(shift);
    m[(49 - shift) * size] += 1;
    const curr = await encode(m, prev, { version: 1, base: shift * 640 }, run);
    assert.equal(curr.frames, shift + 9);
    assert.deepEqual(curr.features, run(m));
    assert.equal(
      (await encode(m, prev, { version: 2, base: shift * 640 }, run)).frames,
      50,
    );
  }
});
test("competing voice cannot amplify target, change phase or pass the mixture through", () => {
  const target = new Float32Array(252 * 258),
    other = target.slice(),
    mix = new Float32Array(251 * 129 * 3);
  const j = 129 * 252;
  target[1] = target[j + 1] = 1;
  target[2] = 0.2;
  other[1] = other[j + 1] = mix[1] = mix[251 * 129 + 1] = 1;
  other[3] = mix[3] = 3;
  mix[2] = 0.2;
  suppress(target, other, mix);
  assert(target[1] < 0.15 && target[1] > 0);
  assert.equal(target[1], target[j + 1]);
  assert.equal(target[3], 0);
  assert.equal(target[2], Math.fround(0.2));
});
test("reject missing, switched and fragmented competing tracks", () => {
  const points = Array.from({ length: 20 }, (_, i) => ({
    at: i * 640,
    otherId: 2,
    other: new Uint8Array(9216),
  }));
  const check = () => competitor(points, 0, 0, 12800);
  assert.equal(check().length, 50 * 88 * 88);
  points[8].otherId = 3;
  assert.equal(check(), undefined);
  points.splice(6, 6);
  assert.equal(check(), undefined);
});
test("delayed detections cannot restore tracking after a video stall", () => {
  const live = Object.assign(Object.create(Live.prototype), {
    s: { state() {} },
    id: 1,
    version: 0,
    end: 0,
    seen: 0,
    lastDelivery: 0,
    nodes: new Set(),
    points: [],
    ring: new Float32Array(128000),
    audio: new Float32Array(0),
  });
  for (let start = 0; start < 16000; start += 256)
    live.receive({ start, samples: new Float32Array(256) });
  assert.equal(live.lost, true);

  const face = { id: 1, roi: [40, 40, 20] };
  for (const at of [1280, 1920, 2560]) {
    live.follow(face, at);
    assert.equal(live.streak, 0);
  }
  assert.equal(live.lost, true);
  assert.equal(live.points.length, 0);

  // The 300 ms limit is inclusive, measured against the microphone clock.
  const boundary = live.end - 4800;
  live.follow(face, boundary - 1);
  assert.equal(live.streak, 0);
  live.follow(face, boundary);
  live.follow(face, boundary + 640);
  assert.equal(live.streak, 2);
  assert.equal(live.lost, true);
});

test("ring stays sample accurate over wrap and discontinuity", () => {
  const live = Object.assign(Object.create(Live.prototype), {
    s: {},
    version: 0,
    end: 0,
    ring: new Float32Array(128000),
    audio: new Float32Array(0),
    nodes: new Set(),
  });
  for (let i = 0; i < 300; i++)
    live.receive({
      start: i * 512,
      samples: Float32Array.from({ length: 512 }, (_, j) => i * 512 + j),
    });
  assert(live.audio.every((x, i) => x === live.end - 64000 + i));
  live.receive({ start: live.end + 512, samples: new Float32Array(512) });
  assert.equal(live.audio.length, 512);
  assert(!live.audio.some(Boolean));
});

test("adaptive hop increases after a sustained slowdown and respects sample boundaries", async () => {
  const outputs = [];
  const live = Object.assign(Object.create(Live.prototype), {
    id: 1,
    version: 1,
    hop: 16,
    slowCount: 0,
    skips: 0,
    pos: 0,
    startAt: 0,
    ctx: { currentTime: 4 },
    points: [{ at: 0, crop: new Uint8Array(9216) }],
    s: {
      infer: { call: async ({ audio }) => ({ pred: audio, ms: 900 }) },
      output: (block) => outputs.push(block),
      fail: (e) => {
        throw e;
      },
    },
  });
  for (let i = 0; i < 3; i++) {
    live.end = live.pos + live.hop * 640 + 1280;
    live.seen = live.end;
    live.audio = Float32Array.from({ length: live.end }, (_, i) => i / 64000);
    await live.pump();
  }
  assert.equal(live.hop, 24);
  assert.deepEqual(
    outputs.map((b) => b.start),
    [0, 10240, 20480],
  );
  assert.equal(live.skips, 0);
  for (const { start, data } of outputs)
    assert(data.every((v, i) => Math.abs(v - (start + i) / 64000) < 1e-6));
});
test("playback schedules continuous blocks and re-primes after a real gap", () => {
  const scheduled = [];
  const ctx = {
    currentTime: 1,
    createBuffer: () => ({ copyToChannel() {} }),
    createBufferSource: () => ({
      connect() {},
      start(when) {
        scheduled.push(when);
      },
      stop() {},
    }),
  };
  const live = Object.assign(Object.create(Live.prototype), {
    ctx,
    s: { ms: 480, delay: 0 },
    nodes: new Set(),
    underruns: 0,
  });
  const x = new Float32Array(10240);
  live.play(x);
  ctx.currentTime = 1.7;
  live.play(x);
  assert.equal(scheduled[0], 1.18);
  assert(Math.abs(scheduled[1] - 1.82) < 1e-9);
  ctx.currentTime = 3;
  live.play(x);
  assert.equal(live.underruns, 1);
  assert(Math.abs(scheduled[2] - 3.24) < 1e-9);
  live.stopPlayer();
  live.s.enhance = true;
  live.warmMs = 350;
  live.dual = false;
  live.play(x);
  assert(Math.abs(scheduled[3] - 3.57) < 1e-9);
  live.dual = true;
  live.play(x);
  assert(Math.abs(scheduled[4] - scheduled[3] - 0.64) < 1e-9);
  live.stopPlayer();
  assert(!live.nodes.size);
});

test("five-channel input matches centered temporal padding", () => {
  const size = 88 * 88;
  for (const n of [1, 4, 18, 50]) {
    const x = Float32Array.from({ length: n * size }, (_, i) => i + 1);
    const stacked = stackFrames(x);
    assert.equal(stacked.length, 5 * x.length);
    for (let i = 0; i < n; i++)
      for (let k = 0; k < 5; k++) {
        const j = i + k - 2;
        const offset = (5 * i + k) * size;
        assert.deepEqual(
          stacked.subarray(offset, offset + size),
          j < 0 || j >= n
            ? new Float32Array(size)
            : x.subarray(j * size, (j + 1) * size),
        );
      }
  }
});

test("choose cadence at selection according to visible faces and measured cost", () => {
  const live = Object.assign(Object.create(Live.prototype), {
    nodes: new Set(),
    s: { enhance: false },
    latest: { faces: [{}] },
    normalHop: 12,
    dualHop: 22,
    version: 0,
  });
  live.reset(0);
  assert.equal(live.hop, 12);
  live.latest.faces.push({});
  live.reset(0);
  assert.equal(live.hop, 16);
  live.normalHop = 20;
  live.reset(0);
  assert.equal(live.hop, 20);
  live.s.enhance = true;
  live.reset(0);
  assert.equal(live.hop, 22);
});
