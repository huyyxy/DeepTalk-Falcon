// Measure scheduled audio coverage on the real Web Audio clock, with simulated capture.
import { chromium } from "playwright-core";
import { execFileSync } from "node:child_process";
import { mkdir } from "node:fs/promises";
import assert from "node:assert/strict";
const dir = "../.validation/web";
await mkdir(dir, { recursive: true });
// Use an uncut pair for normal timing. CUTS replays the short disappearance
// fixture to stress identity resets at the 10.24 s loop boundary.
const single = !!process.env.SINGLE;
if (single)
  execFileSync("ffmpeg", [
    "-loglevel",
    "error",
    "-y",
    "-i",
    "../.validation/medium-s1.mp4",
    "-i",
    "../.validation/medium-falcon.wav",
    "-map",
    "0:v:0",
    "-map",
    "1:a:0",
    "-t",
    "40",
    "-vf",
    "scale=360:640",
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-c:a",
    "aac",
    dir + "/monitor.mp4",
  ]);
else if (!process.env.CUTS)
  execFileSync("ffmpeg", [
    "-loglevel",
    "error",
    "-y",
    ...["s1.mp4", "medium-s1.mp4", "falcon.wav", "medium-falcon.wav"].flatMap(
      (f) => ["-i", "../.validation/" + f],
    ),
    "-filter_complex",
    "[0:v]scale=360:640[l];[1:v]scale=360:640[r];[l][r]hstack=inputs=2[v];[2:a][3:a]amix=inputs=2:normalize=0[m]",
    "-map",
    "[v]",
    "-map",
    "[m]",
    "-t",
    "40",
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-c:a",
    "aac",
    dir + "/monitor.mp4",
  ]);
else
  execFileSync("ffmpeg", [
    "-loglevel",
    "error",
    "-y",
    "-stream_loop",
    "3",
    "-i",
    "../.validation/pair.mkv",
    "-c:v",
    "copy",
    "-c:a",
    "aac",
    dir + "/monitor.mp4",
  ]);
const b = await chromium.launch({
  channel: "chrome",
  args: [
    "--autoplay-policy=no-user-gesture-required",
    "--use-fake-device-for-media-stream",
    "--disable-audio-output",
  ],
});
try {
  const p = await b.newPage();
  p.on("pageerror", (e) => console.error(e));
  if (process.env.DEBUG_LIVE)
    p.on("console", (m) => console.error(m.text().slice(0, 170)));
  await p.route("**/monitor.mp4", (r) =>
    r.fulfill({ path: dir + "/monitor.mp4", contentType: "video/mp4" }),
  );
  await p.goto(process.env.FALCON_URL || "http://127.0.0.1:8173/");
  await p.evaluate(() => {
    const original = AudioBufferSourceNode.prototype.start;
    window.blocks = [];
    const stop = AudioBufferSourceNode.prototype.stop;
    AudioBufferSourceNode.prototype.stop = function (...args) {
      const block = window.blocks.find((b) => b.at === this.timestamp);
      if (block)
        block.end = Math.max(
          block.at,
          Math.min(block.end, this.context.currentTime),
        );
      return stop.apply(this, args);
    };
    AudioBufferSourceNode.prototype.start = function (at) {
      this.timestamp = at;
      window.clock = this.context;
      window.blocks.push({
        at,
        end: at + this.buffer.duration,
        now: this.context.currentTime,
        ms: parseInt(
          document.getElementById("perf").textContent.match(/\d+/)?.[0] || 0,
        ),
      });
      const block = window.blocks.at(-1);
      queueMicrotask(() => {
        block.delay = Number(
          document.querySelector("#perf").textContent.match(/\d+/g)?.[1],
        );
        block.queue = Math.round(1000 * (block.at - block.now));
        block.ms = Number(
          document.getElementById("perf").textContent.match(/\d+/)?.[0] || 0,
        );
      });
      return original.call(this, at);
    };
    navigator.mediaDevices.getUserMedia = async () => {
      const v = (window.fixture = document.createElement("video"));
      v.src = "monitor.mp4";
      v.loop = true;
      v.muted = true;
      await v.play();
      return v.captureStream();
    };
  });
  if (process.env.DEBUG_LIVE)
    await p.evaluate(() =>
      setInterval(
        () =>
          console.log(
            document.getElementById("status").textContent,
            document.getElementById("error").textContent,
            document.getElementById("perf").textContent,
            document.querySelectorAll(".box").length,
          ),
        500,
      ),
    );
  await p.click("#camera");
  if (process.env.DUAL) {
    await p.waitForSelector(".box:enabled");
    await p.check("#enhance");
  }
  await p.click(single ? '.box[data-id="1"]' : '.box[data-id="2"]');

  await p.waitForFunction(
    () => window.blocks.length || document.getElementById("error").textContent,
    null,
    { timeout: 30000 },
  );
  await p.waitForFunction(
    (ms) =>
      document.querySelector("#error").textContent ||
      window.clock.currentTime - window.blocks[0].at >= ms / 1000,
    Number(process.env.DURATION || 20000),
    { polling: 100, timeout: 90000 },
  );
  const { blocks, perf, error, now } = await p.evaluate(() => ({
    now: window.clock?.currentTime,
    blocks: window.blocks,
    perf: document.querySelector("#perf").textContent,
    error: document.querySelector("#error").textContent,
  }));
  assert(!error, error);
  assert(blocks.length > 0);
  const gaps = blocks
    .slice(1)
    .map((v, i) => Math.max(0, Math.round(1000 * (v.at - blocks[i].end))))
    .filter((g) => g > 0);
  const covered = blocks.reduce(
    (a, b) => a + Math.max(0, Math.min(now, b.end) - b.at),
    0,
  );
  const ms = blocks
    .map((b) => b.ms)
    .filter(Boolean)
    .sort((a, b) => a - b);
  const percentile = (values, q) =>
    values.sort((a, b) => a - b)[Math.ceil(values.length * q) - 1];
  console.log(
    JSON.stringify({
      backend: await p.textContent("#model"),
      delayMedian: percentile(
        blocks.map((b) => b.delay),
        0.5,
      ),
      delayP95: percentile(
        blocks.map((b) => b.delay),
        0.95,
      ),
      queueMedian: percentile(
        blocks.map((b) => b.queue),
        0.5,
      ),
      captureMedian: percentile(
        blocks.map((b) => b.delay - b.queue - b.ms),
        0.5,
      ),
      count: blocks.length,
      seconds: now - blocks[0].at,
      covered,
      coverage: covered / (now - blocks[0].at),
      firstWait: blocks[0].at - blocks[0].now,
      median: ms[Math.floor(ms.length / 2)],
      gaps,
      totalGapMs: gaps.reduce((a, b) => a + b, 0),
      perf,
      blocks,
    }),
  );
  await p.click("#stop");
} finally {
  await b.close();
}
