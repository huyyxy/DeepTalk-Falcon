import { Channel, abort } from "./media.js";
import { Live } from "./live.js";
import { t, toggle, translate } from "./labels.js";
import { paint, drawBars } from "./art.js";
const $ = (id) => document.getElementById(id);
let session;
let mirrored = true;

const MODEL_KEYS = ["face", "visual", "separator"];
const formatMb = (bytes) => (bytes / (1024 * 1024)).toFixed(1);

function layout() {
  const canvas = $("frame"),
    stage = $("stage");
  const scale = Math.min(
    stage.clientWidth / canvas.width,
    stage.clientHeight / canvas.height,
  );
  Object.assign($("screen").style, {
    width: canvas.width * scale + "px",
    height: canvas.height * scale + "px",
  });
}
new ResizeObserver(layout).observe($("stage"));

function showError(e) {
  if (e.name !== "AbortError")
    $("error").textContent =
      e.name === "NotAllowedError" ? t("denied") : t(e.message || String(e));
}

function renderLoader(s) {
  const show = !!(s && s.busy);
  $("loader").hidden = !show;
  if (!show) return;

  let weight = 0;
  for (const key of MODEL_KEYS) {
    const p = s.progress[key];
    const row = document.querySelector(`[data-model="${key}"]`);
    const label = $("m-" + key);
    let frac = 0;
    let text = t("stageWait");
    let done = false;
    if (p.stage === "download") {
      if (p.total > 0) {
        frac = Math.min(1, p.loaded / p.total) * 0.8;
        text = `${formatMb(p.loaded)} / ${formatMb(p.total)} MB`;
      } else if (p.loaded > 0) {
        frac = 0.35;
        text = `${formatMb(p.loaded)} MB`;
      } else {
        frac = 0.05;
        text = "0%";
      }
    } else if (p.stage === "init") {
      frac = 0.9;
      text = t("stageInit");
    } else if (p.stage === "ready") {
      frac = 1;
      text = t("stageReady");
      done = true;
    }
    weight += frac;
    if (label) label.textContent = text;
    if (row) {
      row.classList.toggle("done", done);
      row.classList.toggle("active", !done && p.stage !== "wait");
    }
  }

  let pct = Math.round((weight / MODEL_KEYS.length) * 84);
  let title = t("loadModels");
  if (s.stage === "warmup") {
    pct = Math.max(pct, 90);
    title = t("loadWarmup");
  } else if (s.stage === "camera") {
    pct = Math.max(pct, 96);
    title = t("loadCamera");
  }
  $("loaderTitle").textContent = title;
  $("loaderPct").textContent = pct + "%";
  $("loaderFill").style.width = pct + "%";
}

function render() {
  const s = session;
  const ready = !!(s && !s.busy);
  document.body.classList.toggle("is-live", ready);
  renderLoader(s);
  $("viewerBar").hidden = !s;
  $("liveState").textContent = t(ready ? "liveView" : "starting");
  $("mirror").hidden = !ready;
  $("mirror").classList.toggle("active", mirrored);
  $("mirror").setAttribute("aria-pressed", String(mirrored));
  $("frame").classList.toggle("unmirrored", !mirrored);
  $("route").hidden = !ready;
  $("waves").hidden = !ready;
  $("target").hidden = !ready;
  $("pause").disabled = !s?.id || s.busy || s.routing;
  $("pause").textContent = t(s?.paused ? "resume" : "pause");
  $("welcome").hidden = !!s;
  $("stop").hidden = !s;
  $("screen").hidden = !s?.drawn;
  $("model").textContent =
    "Falcon Small" +
    (s?.gpu ? " · WebGPU" : "") +
    (s?.threads ? " · WASM ×" + s.threads : "");
  $("live").hidden = !ready;
  $("quality").hidden = !ready;
  $("enhance").disabled = !s || s.busy || !!s.routing;
  $("qualityNote").textContent = s?.enhance
    ? t(
        s.live?.dominant && s.id
          ? "dominant"
          : s.live?.dual && !s.live.lost && s.id
            ? "activeDual"
            : "needDual",
      )
    : "";
  $("clear").disabled = !s?.id || s.busy;
  $("count").textContent = s?.people.size || 0;
  $("empty").hidden = !!s?.people.size;
  let msg = "";
  if (ready) {
    const state = !s.id
      ? "selectLive"
      : s.paused
        ? "paused"
        : s.live.lost
          ? "waiting"
          : s.live.nodes.size
            ? "listen"
            : "preparing";
    msg = t(state) + (s.id ? " #" + s.id : "");
  }
  $("status").classList.toggle("playing", !!s?.live?.nodes.size);
  $("status").textContent = msg;
  const perf =
    s?.ms && !s.live?.lost
      ? t("infer") +
        " " +
        s.ms +
        " ms · " +
        t("delay") +
        " " +
        s.delay +
        " ms · " +
        t("skip") +
        " " +
        s.skips +
        " · " +
        t("stalls") +
        " " +
        s.live.underruns +
        (s.ms > s.live.period ? " · " + t("slow") : "")
      : "";
  $("perf").textContent = perf;
}

function button(cls, id) {
  const btn = document.createElement("button");
  btn.className = cls + (id === session.id ? " active" : "");
  btn.dataset.id = id;
  btn.disabled = session.busy;
  btn.setAttribute("aria-pressed", String(session.id === id));
  btn.setAttribute("aria-label", t("person") + " #" + id);
  btn.onclick = () => session.select(id);
  return btn;
}

function cards() {
  const s = session;
  $("list").replaceChildren();
  if (!s) return;
  for (const [id, img] of s.people) {
    const btn = button("person", id),
      label = document.createElement("span"),
      info = document.createElement("small");
    label.textContent = t(s.id === id ? "locked" : "person") + " #" + id;
    info.textContent = t(s.live.lost && s.id === id ? "waiting" : "inView");
    label.append(info);
    btn.append(img, label);
    $("list").append(btn);
  }
}

function boxes() {
  const s = session;
  const layer = $("boxes"),
    keep = new Set();
  for (const {
    id,
    box: [x, y, r, b],
  } of s.visible) {
    let btn = layer.querySelector('[data-id="' + id + '"]');
    if (!btn) {
      btn = button("box", id);
      const label = document.createElement("span");
      label.textContent = "#" + id;
      btn.append(label);
      layer.append(btn);
    }
    keep.add(btn);
    btn.disabled = s.busy;
    btn.classList.toggle("active", s.id === id);
    btn.setAttribute("aria-pressed", String(s.id === id));
    const w = $("frame").width,
      h = $("frame").height;
    Object.assign(btn.style, {
      left: (100 * (mirrored ? w - r : x)) / w + "%",
      top: (100 * y) / h + "%",
      width: (100 * (r - x)) / w + "%",
      height: (100 * (b - y)) / h + "%",
    });
  }
  for (const btn of [...layer.children]) if (!keep.has(btn)) btn.remove();
}

function captureThumb(canvas, [x, y, r, b], img) {
  const c = document.createElement("canvas");
  c.width = c.height = 112;
  c.getContext("2d").drawImage(canvas, x, y, r - x, b - y, 0, 0, 112, 112);
  const target = img || new Image();
  target.alt = "";
  target.src = c.toDataURL("image/jpeg");
  return target;
}

const micBuf = new Float32Array(512);
const outBuf = new Float32Array(512);
const HISTORY_BARS = 100; // 10 seconds at 100 ms per bar
const SAMPLE_MS = 100;
const micHist = new Float32Array(HISTORY_BARS);
const outHist = new Float32Array(HISTORY_BARS);
let histHead = 0;
let lastBarAt = 0;
let micPeak = 0;
let outPeak = 0;
let waveRaf = 0;

function resetWaveHistory() {
  micHist.fill(0);
  outHist.fill(0);
  histHead = 0;
  lastBarAt = 0;
  micPeak = 0;
  outPeak = 0;
}

function measureRms(buf) {
  let sum = 0;
  for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
  return Math.sqrt(sum / buf.length);
}

function rmsToLevel(rms) {
  if (rms < 1e-4) return 0;
  const db = 20 * Math.log10(rms);
  return Math.max(0, Math.min(1, (db + 54) / 46));
}

function formatDb(rms) {
  if (rms < 1e-4) return "-- dB";
  return Math.max(-60, Math.round(20 * Math.log10(rms))) + " dB";
}

function waveLoop(now) {
  const s = session;
  if (!s || s.busy || !s.live) {
    waveRaf = 0;
    return;
  }
  const inA = s.live.inAnalyser;
  const outA = s.live.outAnalyser;
  let micRms = 0;
  let outRms = 0;
  if (inA) {
    inA.getFloatTimeDomainData(micBuf);
    micRms = measureRms(micBuf);
    micPeak = Math.max(micPeak, rmsToLevel(micRms));
  }
  const outActive = !!(outA && s.id && !s.paused && !s.live.lost);
  if (outActive) {
    outA.getFloatTimeDomainData(outBuf);
    outRms = measureRms(outBuf);
    outPeak = Math.max(outPeak, rmsToLevel(outRms));
  }
  if (!lastBarAt) lastBarAt = now;
  const elapsed = now - lastBarAt;
  if (elapsed >= SAMPLE_MS) {
    const steps = Math.min(HISTORY_BARS, Math.floor(elapsed / SAMPLE_MS));
    for (let i = 0; i < steps; i++) {
      micHist[histHead] = i === 0 ? micPeak : rmsToLevel(micRms);
      outHist[histHead] = outActive ? (i === 0 ? outPeak : rmsToLevel(outRms)) : 0;
      histHead = (histHead + 1) % HISTORY_BARS;
    }
    micPeak = 0;
    outPeak = 0;
    lastBarAt += steps * SAMPLE_MS;
    if (!document.hidden) {
      $("micDb").textContent = formatDb(micRms);
      $("outDb").textContent = outActive ? formatDb(outRms) : "-- dB";
      drawBars($("micWave"), micHist, histHead, "56, 189, 248");
      drawBars($("outWave"), outHist, histHead, "52, 211, 153");
    }
  }
  waveRaf = requestAnimationFrame(waveLoop);
}

class Session {
  constructor() {
    this.enhance = false;
    this.outputVersion = 0;
    this.busy = true;
    this.level = 0;
    this.stage = "models";
    this.progress = {
      face: { stage: "wait", loaded: 0, total: 0 },
      visual: { stage: "wait", loaded: 0, total: 0 },
      separator: { stage: "wait", loaded: 0, total: 0 },
    };
    this.people = new Map();
    this.thumbAge = new Map();
    this.visible = [];
  }
  check() {
    if (this !== session) throw abort();
  }
  fail(e) {
    if (this === session) {
      end();
      showError(e);
    }
  }
  onProgress = (p) => {
    if (this !== session || !this.progress[p.key]) return;
    this.progress[p.key] = p;
    renderLoader(this);
  };
  onStage(stage) {
    if (this !== session) return;
    this.stage = stage;
    renderLoader(this);
  }
  async start() {
    try {
      this.live = new Live(this, $("feed"));
      this.face = new Channel("./face.js", this.onProgress);
      this.infer = new Channel("./infer.js", this.onProgress);
      const [, threads] = await Promise.all([
        this.face.call({ load: true }),
        this.infer.call({ load: true }),
      ]);
      this.check();
      this.threads = threads;
      await this.live.start();
      this.check();
      this.refreshOutputs();
      navigator.mediaDevices.addEventListener(
        "devicechange",
        this.devicesChanged,
      );
      this.busy = false;
      this.level = 0;
      this.state();
      resetWaveHistory();
      drawBars($("micWave"), micHist, histHead, "56, 189, 248");
      drawBars($("outWave"), outHist, histHead, "52, 211, 153");
      if (!waveRaf) waveRaf = requestAnimationFrame(waveLoop);
    } catch (e) {
      this.fail(e);
    }
  }
  preview(canvas, faces) {
    this.visible = faces;
    this.drawn = true;
    const frame = $("frame");
    if (frame.width !== canvas.width || frame.height !== canvas.height) {
      frame.width = canvas.width;
      frame.height = canvas.height;
    }
    frame.getContext("2d").drawImage(canvas, 0, 0);
    $("screen").hidden = false;
    layout();
    let changed = false;
    for (const { id, box } of faces) {
      if (!this.people.has(id)) {
        this.people.set(id, captureThumb(canvas, box));
        this.thumbAge.set(id, 1);
        changed = true;
      } else {
        const age = (this.thumbAge.get(id) || 0) + 1;
        this.thumbAge.set(id, age);
        if (age === 12 || age === 30) {
          captureThumb(canvas, box, this.people.get(id));
        }
      }
    }
    for (const [id] of this.people)
      if (id !== this.id && !faces.some((f) => f.id === id)) {
        this.people.delete(id);
        this.thumbAge.delete(id);
        changed = true;
      }
    if (changed) cards();
    boxes();
    render();
  }
  state() {
    cards();
    boxes();
    render();
  }
  select(id) {
    if (this.busy || (id && this.routing)) return;
    if (id === this.id) {
      if (this.paused && id) this.pause(false);
      return;
    }
    $("error").textContent = "";
    if (id && !this.visible.some((f) => f.id === id)) return;
    this.paused = false;
    this.id = id;
    this.level = 0;
    if (this.live && id) this.live.ctx.resume().catch((e) => this.fail(e));
    this.live?.select(id);
    this.ms = 0;
    this.state();
  }
  output({ data }, ms, skips, delay) {
    if (this.paused || !this.id || this.routing) return;
    this.delay = delay;
    this.ms = ms;
    this.skips = skips;
    this.level = Math.min(
      1,
      Math.sqrt(data.reduce((v, x) => v + x * x, 0) / data.length) * 10,
    );
    this.live.play(data);
    render();
  }
  pause(value) {
    if (!this.id) return;
    this.paused = value;
    this.level = this.ms = 0;
    if (!value) {
      $("error").textContent = "";
      this.live.ctx.resume().catch((e) => this.fail(e));
    }
    // Invalidate pending inference and resume from the current microphone clock.
    this.live.select(value ? null : this.id);
    this.state();
  }
  devicesChanged = () => {
    if (session !== this) return;
    this.outputVersion++;
    this.pause(true);
    showError(Error("changedSink"));
    this.refreshOutputs();
  };
  async refreshOutputs() {
    const ctx = this.live.ctx,
      menu = $("sink");
    if (
      typeof ctx.setSinkId !== "function" ||
      !navigator.mediaDevices.enumerateDevices
    )
      return;
    const devices = await navigator.mediaDevices
      .enumerateDevices()
      .catch(() => []);
    if (session !== this) return;
    const options = devices.filter(
      (d) =>
        d.kind === "audiooutput" &&
        d.deviceId &&
        d.deviceId !== "default" &&
        d.label,
    );
    const def = new Option(t("defaultSink"), "");
    def.dataset.t = "defaultSink";
    menu.replaceChildren(
      def,
      ...options.map((d) => new Option(d.label, d.deviceId)),
    );
    menu.value = ctx.sinkId || "";
    menu.hidden = !options.length;
  }
  async changeOutput(id) {
    if (this.routing) return;
    this.routing = true;
    $("sink").disabled = true;
    $("error").textContent = "";
    const resume = !this.paused && this.id,
      version = this.outputVersion;
    this.pause(true);
    try {
      await this.live.ctx.setSinkId(id);
      if (
        session === this &&
        resume &&
        resume === this.id &&
        this.outputVersion === version
      )
        this.pause(false);
    } catch {
      if (session === this) {
        $("sink").value = this.live.ctx.sinkId || "";
        showError(Error("sinkError"));
      }
    } finally {
      if (session === this) {
        this.routing = false;
        $("sink").disabled = false;
        render();
      }
    }
  }
}

function end() {
  const s = session;
  session = null;
  if (waveRaf) {
    cancelAnimationFrame(waveRaf);
    waveRaf = 0;
  }
  resetWaveHistory();
  if (s?.live)
    navigator.mediaDevices?.removeEventListener(
      "devicechange",
      s.devicesChanged,
    );
  s?.live?.close();
  s?.face?.close();
  s?.infer?.close();
  $("sink").hidden = true;
  $("sink").disabled = false;
  $("sink").replaceChildren();
  $("enhance").checked = false;
  $("frame").width = 1;
  $("boxes").replaceChildren();
  cards();
  render();
}

function begin() {
  end();
  $("error").textContent = "";
  session = new Session();
  render();
  session.start();
}

$("camera").onclick = () => begin();
$("stop").onclick = end;
$("mirror").onclick = () => {
  mirrored = !mirrored;
  render();
  if (session) boxes();
};
$("clear").onclick = () => session.select(null);
$("enhance").onchange = () => {
  const s = session;
  s.enhance = $("enhance").checked;
  s.ms = 0;
  s.level = 0;
  if (s.live && s.id && !s.paused) s.live.select(s.id);
  render();
};
$("pause").onclick = () => session.pause(!session.paused);
$("sink").onchange = () => session.changeOutput($("sink").value);
$("lang").onclick = () => {
  toggle();
  translate();
  render();
  cards();
  if (session) boxes();
};
window.addEventListener("pagehide", end);
paint();
translate();
render();
