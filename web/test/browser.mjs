import { execFileSync } from "node:child_process";
import { chromium } from "playwright-core";
import { readFile, mkdir } from "node:fs/promises";
import assert from "node:assert/strict";
const dir = "../.validation/web";
await mkdir(dir, { recursive: true });
const browser = await chromium.launch({
  headless: true,
  channel: "chrome",
  args: [
    "--autoplay-policy=no-user-gesture-required",
    "--use-fake-device-for-media-stream",
    "--disable-audio-output",
  ],
});
const url = process.env.FALCON_URL || "http://127.0.0.1:8173/";
async function page() {
  const p = await browser.newPage({ viewport: { width: 1360, height: 900 } });
  p.on("pageerror", (e) => console.error("page error", e));
  p.on("console", (m) => {
    if (m.type() === "error") console.error(m.text());
  });
  p.setDefaultTimeout(120000);
  await p.route("**/*", (r) =>
    r.request().url().startsWith(url) ? r.continue() : r.abort(),
  );
  await p.goto(url);
  await p.evaluate(() =>
    new MutationObserver(() =>
      console.log(document.getElementById("error").textContent),
    ).observe(document.getElementById("error"), { childList: true }),
  );
  return p;
}
async function save(p, file) {
  const down = p.waitForEvent("download");
  await p.locator(".track a").first().click();
  await (await down).saveAs(dir + "/" + file + ".wav");
  const data = await readFile(dir + "/" + file + ".wav");
  assert.equal(data.readUInt32LE(24), 16000);
  assert.equal(data.readUInt16LE(22), 1);
  assert.equal(data.readUInt32LE(40), data.length - 44);
  assert(data.subarray(44).some((x) => x));
  return data;
}
async function fileTest() {
  const p = await page();
  await p.screenshot({ path: dir + "/home.png" });
  await p.click("#lang");
  assert.equal(await p.textContent("h1"), "Live voice isolation");
  await p.click("#lang");
  await p.setInputFiles("#file", "../.validation/pair.mkv");
  await p.waitForSelector(".box:enabled, #error:not(:empty)");
  assert.equal(await p.textContent("#error"), "");
  assert.equal(await p.locator(".person").count(), 2);
  const left = p.locator('.box[data-id="1"]');
  await left.click();
  assert.equal(await p.getAttribute(".person.active", "data-id"), "1");
  await p.screenshot({ path: dir + "/people.png" });
  await p.setViewportSize({ width: 390, height: 844 });
  await p.waitForFunction(
    () =>
      document.getElementById("frame").clientWidth <=
      document.getElementById("stage").clientWidth,
  );
  for (const box of await p.locator(".box").all()) {
    const rect = await box.boundingBox();
    assert(rect.x >= 0 && rect.x + rect.width <= 390);
  }
  assert((await p.locator("#stage").boundingBox()).width <= 390);
  await p.waitForTimeout(200);
  await p.screenshot({ path: dir + "/mobile.png", fullPage: true });
  await p.setViewportSize({ width: 1360, height: 900 });
  for (const id of [1, 2]) {
    if (id === 2) {
      await p.click('.person[data-id="2"]');
      assert.equal(await p.getAttribute(".box.active", "data-id"), "2");
    }
    await p.click("#run");
    await p.waitForSelector('.track[data-id="' + id + '"], #error:not(:empty)');
    assert.equal(await p.textContent("#error"), "");
    const data = await save(p, "face-" + id);
    assert.equal(data.length, 44 + 2 * 163840);
    assert.equal(
      data.subarray(44 + 128000, 44 + 192000).some((x) => x),
      id === 2,
    );
    console.log("file", id, data.length);
  }
  await p.locator("#seek").evaluate((el) => {
    el.value = 150;
    el.dispatchEvent(new Event("input"));
  });
  await p.waitForFunction(
    () => document.getElementById("position").textContent === "00:06",
  );
  await p.click("#sample");
  await p.waitForSelector(".track span,#error:not(:empty)");
  assert.equal(await p.textContent("#error"), "");
  assert.equal((await save(p, "preview")).length, 44 + 2 * (163840 - 96000));
  await p.click("#clear");
  assert(await p.isDisabled("#run"));
  await p.click("#stop");
  assert.equal(await p.locator(".person").count(), 0);
  await p.close();
}
async function vfrTest() {
  const p = await page();
  await p.setInputFiles("#file", "../.validation/vfr.mp4");
  await p.waitForSelector(".box:enabled,#error:not(:empty)");
  assert.equal(await p.textContent("#error"), "");
  await p.locator(".box").first().click();
  await p.click("#run");
  await p.waitForSelector(".track,#error:not(:empty)");
  assert.equal(await p.textContent("#error"), "");
  const data = await save(p, "vfr");
  assert.equal(data.length, 44 + 37936 * 2);
  console.log("VFR/AAC", (data.length - 44) / 2);
  await p.close();
}
async function liveTest() {
  execFileSync("ffmpeg", [
    "-loglevel",
    "error",
    "-y",
    "-i",
    "../.validation/pair.mkv",
    "-c:v",
    "copy",
    "-c:a",
    "aac",
    dir + "/simulated.mp4",
  ]);
  const p = await page();
  await p.route("**/fixture.mp4", (r) =>
    r.fulfill({ path: dir + "/simulated.mp4", contentType: "video/mp4" }),
  );
  await p.evaluate(() => {
    window.starts = [];
    window.hasSignal = false;
    navigator.mediaDevices.enumerateDevices = async () => [
      {
        kind: "audiooutput",
        deviceId: "test-output",
        label: "Test headphones",
      },
      {
        kind: "audiooutput",
        deviceId: "missing-output",
        label: "Disconnected",
      },
    ];
    AudioContext.prototype.setSinkId = async function (id) {
      if (id === "missing-output") throw Error("unavailable");
      window.requestedOutput = id;
      Object.defineProperty(this, "sinkId", { value: id, configurable: true });
    };
    window.stops = [];
    for (const name of ["start", "stop"]) {
      const orig = AudioBufferSourceNode.prototype[name];
      AudioBufferSourceNode.prototype[name] = function (...a) {
        if (name === "start")
          window.hasSignal ||= this.buffer
            .getChannelData(0)
            .some((v) => Math.abs(v) > 1e-5);
        window[name + "s"].push(performance.now());
        return orig.apply(this, a);
      };
    }
    navigator.mediaDevices.getUserMedia = async () => {
      const v = (window.fixture = document.createElement("video"));
      v.src = "fixture.mp4";
      v.loop = true;
      v.muted = true;
      await v.play();
      return (window.stream = v.captureStream());
    };
  });
  if (process.env.NO_GPU)
    await p.route("**/ort.webgpu.min.mjs", (r) => r.abort());
  assert.match(await p.textContent("#welcome"), /耳机/);
  await p.click("#camera");
  await p.waitForSelector('.box[data-id="1"]:enabled,#error:not(:empty)', {
    timeout: 15000,
  });
  assert.equal(await p.textContent("#error"), "");
  if (process.env.NO_GPU)
    assert.doesNotMatch(await p.textContent("#model"), /WebGPU/);
  const a = p.locator('.box[data-id="1"]'),
    b = p.locator('.box[data-id="2"]');
  assert((await a.boundingBox()).x > (await b.boundingBox()).x);
  assert(await p.isHidden("#run"));
  assert(await p.isHidden("#results"));
  assert(await p.isVisible("#route"));
  assert.equal(await p.evaluate(() => window.starts.length), 0);
  await p.selectOption("#sink", "test-output");
  assert.equal(await p.evaluate(() => window.requestedOutput), "test-output");
  await b.click();
  await p.waitForFunction(
    () =>
      window.starts.length > 0 || document.querySelector("#error").textContent,
    null,
    { timeout: 25000 },
  );
  console.log(
    "live",
    await p.textContent("#perf"),
    await p.textContent("#error"),
  );
  await p.screenshot({ path: dir + "/camera.png" });
  assert.match(await p.textContent("#status"), /正在监听 #2/);
  await p.click("#pause");
  const paused = await p.evaluate(() => window.starts.length);
  await p.waitForTimeout(1300);
  assert.equal(await p.evaluate(() => window.starts.length), paused);
  assert.match(await p.textContent("#status"), /已暂停/);
  await p.click("#pause");
  await p.waitForFunction((n) => window.starts.length > n, paused, {
    timeout: 15000,
  });
  await p.evaluate(() =>
    navigator.mediaDevices.dispatchEvent(new Event("devicechange")),
  );
  assert.match(await p.textContent("#status"), /已暂停/);
  assert.match(await p.textContent("#error"), /耳机/);
  await p.click("#pause");
  await p.waitForFunction((n) => window.starts.length > n + 1, paused, {
    timeout: 15000,
  });
  await p.waitForFunction(() => window.hasSignal, null, { timeout: 15000 });
  await p.selectOption("#sink", "missing-output");
  assert.equal(await p.inputValue("#sink"), "test-output");
  assert.match(await p.textContent("#status"), /已暂停/);
  assert.match(await p.textContent("#error"), /无法切换/);
  assert.equal(await p.locator(".track").count(), 0);
  await p.click('.person[data-id="1"]', { timeout: 15000 });
  assert.equal(await p.getAttribute(".box.active", "data-id"), "1");
  await p.waitForFunction(
    () => document.getElementById("status").textContent.includes("正在监听 #1"),
    null,
    { timeout: 15000 },
  );
  await p.click("#clear");
  const starts = await p.evaluate(() => window.starts.length);
  await p.waitForTimeout(2000);
  assert.equal(await p.evaluate(() => window.starts.length), starts);
  await p.click("#stop");
  assert.equal(await p.locator(".track").count(), 0);
  assert(
    await p.evaluate(() =>
      window.stream.getTracks().every((t) => t.readyState === "ended"),
    ),
  );
  console.log(
    "live playback",
    starts,
    "stops",
    await p.evaluate(() => window.stops.length),
  );
  await p.close();
}
try {
  if (process.argv[2] !== "live") await fileTest();
  if (process.env.FALCON_VFR) await vfrTest();
  if (process.argv[2] !== "file") await liveTest();
} finally {
  await browser.close();
}
