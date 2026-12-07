import { Channel, openFile, extract, abort } from "./media.js";
import { wav } from "./dsp.js";
import { Live } from "./live.js";
import { t, toggle, translate } from "./labels.js";
import { paint } from "./art.js";
const $ = (id) => document.getElementById(id);
const clock = (s) =>
  [Math.floor(s / 60), Math.floor(s % 60)]
    .map((x) => String(x).padStart(2, "0"))
    .join(":");
let session,
  number = 0;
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
function addTrack(id, pcm, at) {
  const row = document.createElement("div"),
    a = document.createElement("a"),
    audio = document.createElement("audio"),
    remove = document.createElement("button");
  row.className = "track";
  row.dataset.id = id;
  const url = URL.createObjectURL(wav(pcm));
  a.href = url;
  a.download = "falcon-" + ++number + "-face-" + id + ".wav";
  a.dataset.t = "save";
  a.textContent = t("save");
  audio.src = url;
  audio.controls = true;
  audio.preload = "metadata";
  audio.onplay = () => {
    if (session?.camera) return audio.pause();
    silence(audio);
  };
  remove.textContent = "×";
  remove.title = t("close");
  remove.onclick = () => {
    audio.pause();
    URL.revokeObjectURL(url);
    row.remove();
    $("hint").hidden = !!document.querySelector(".track");
    render();
  };
  row.append("#" + id);
  if (at !== undefined) {
    const tag = document.createElement("span");
    tag.textContent = t("preview") + " · " + clock(at / 16000);
    row.append(tag);
  }
  row.append(audio, a, remove);
  $("hint").hidden = true;
  $("tracks").prepend(row);
}
function silence(except) {
  for (const a of document.querySelectorAll("audio"))
    if (a !== except) a.pause();
}
function render() {
  const s = session;
  const file = !!s?.file;
  $("title").textContent = t(file ? "title" : "liveTitle");
  $("lead").textContent = t(file ? "fileLead" : "lead");
  $("source").textContent = t(file ? "source" : "liveSource");
  $("stop").textContent = t(s?.camera ? "endLive" : "stop");
  $("transport").hidden = !file;
  $("route").hidden = !s?.camera;
  $("results").hidden =
    !!s?.camera || (!file && !document.querySelector(".track"));
  $("run").hidden = !file;
  $("pause").disabled = !s?.id || s.busy || s.routing;
  $("pause").textContent = t(s?.paused ? "resume" : "pause");
  $("welcome").hidden = !!s;
  $("stop").hidden = !s;
  $("screen").hidden = !s?.drawn;
  $("name").textContent = s?.camera ? t("cameraName") : s?.file?.name || "";
  $("model").textContent =
    "Falcon Small" +
    (s?.gpu ? " · WebGPU" : "") +
    (s?.threads ? " · WASM ×" + s.threads : "");
  $("live").hidden = !s?.camera;
  $("quality").hidden = !s;
  $("enhance").disabled = !s || s.busy || !!s.routing;
  $("qualityNote").textContent = s?.enhance
    ? t(
        !s.camera
          ? "dualFile"
          : s.live?.dominant && s.id
            ? "dominant"
            : s.live?.dual && !s.live.lost && s.id
              ? "activeDual"
              : "needDual",
      )
    : "";
  $("runLabel").textContent = t("run");
  $("run").disabled = !s?.id || s.busy;
  $("sample").hidden = !s?.id || s.camera;
  $("sample").disabled = !s?.id || s.busy;
  $("clear").disabled = !s?.id || s.busy;
  $("seek").disabled = !s?.frames?.length || s.busy;
  $("count").textContent = s?.people.size || 0;
  $("empty").hidden = !!s?.people.size;
  $("level").style.width = (s?.live?.lost ? 0 : s?.level || 0) * 100 + "%";
  let msg = t("idle");
  if (s) {
    if (s.busy)
      msg =
        t(s.phase) +
        (s.phase === "load" ? "" : " " + Math.round(s.level * 100) + "%");
    else if (s.completed) msg = t("done") + " · #" + s.id;
    else if (s.camera) {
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
    } else if (s.id)
      msg =
        t(s.visible.some((f) => f.id === s.id) ? "locked" : "waiting") +
        " #" +
        s.id;
    else msg = t(s.people.size ? "choose" : "none");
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
        (s.camera ? " · " + t("stalls") + " " + s.live.underruns : "") +
        (s.camera && s.ms > s.live.period ? " · " + t("slow") : "")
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
  for (const [id, p] of s.people) {
    const btn = button("person", id),
      label = document.createElement("span"),
      info = document.createElement("small");
    label.textContent = t(s.id === id ? "locked" : "person") + " #" + id;
    info.textContent = s.camera
      ? t(s.live.lost && s.id === id ? "waiting" : "inView")
      : clock(p.at / 16000);
    label.append(info);
    btn.append(p.img, label);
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
      left: (100 * (s.camera ? w - r : x)) / w + "%",
      top: (100 * y) / h + "%",
      width: (100 * (r - x)) / w + "%",
      height: (100 * (b - y)) / h + "%",
    });
  }
  for (const btn of [...layer.children]) if (!keep.has(btn)) btn.remove();
}
function thumbnail(canvas, [x, y, r, b]) {
  const c = document.createElement("canvas");
  c.width = c.height = 112;
  c.getContext("2d").drawImage(canvas, x, y, r - x, b - y, 0, 0, 112, 112);
  const img = new Image();
  img.alt = "";
  img.src = c.toDataURL("image/jpeg");
  return img;
}
class Session {
  constructor(file) {
    this.file = file;
    this.camera = !file;
    this.enhance = false;
    this.outputVersion = 0;
    this.busy = true;
    this.phase = "load";
    this.level = 0;
    this.people = new Map();
    this.visible = [];
    this.seekVersion = 0;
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
  async start() {
    try {
      if (this.camera) this.live = new Live(this, $("feed"));
      this.face = new Channel("./face.js");
      this.infer = new Channel("./infer.js");
      const [, threads] = await Promise.all([
        this.face.call({ load: true, camera: this.camera }),
        this.infer.call({ load: true, camera: this.camera }),
      ]);
      this.check();
      this.threads = threads;
      if (this.camera) {
        await this.live.start();
        this.check();
        this.refreshOutputs();
        navigator.mediaDevices.addEventListener(
          "devicechange",
          this.devicesChanged,
        );
      } else {
        this.phase = "scan";
        render();
        await openFile(this, this.file);
        this.check();
        $("seek").max = this.frames.length - 1;
        $("duration").textContent = clock(this.pcm.length / 16000);
        await this.seek(
          Math.max(
            0,
            this.frames.findIndex((f) => f.faces.length),
          ),
        );
      }
      this.check();
      this.busy = false;
      this.level = 0;
      this.state();
    } catch (e) {
      this.fail(e);
    }
  }
  preview(canvas, faces, at, n) {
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
        this.people.set(id, { img: thumbnail(canvas, box), at });
        changed = true;
      }
      this.people.get(id).seen = at;
    }
    if (this.camera)
      for (const [id] of this.people)
        if (id !== this.id && !faces.some((f) => f.id === id)) {
          this.people.delete(id);
          changed = true;
        }
    if (changed) cards();
    if (n) this.level = at / n;
    $("position").textContent = clock(at / 16000);
    if (this.camera) $("duration").textContent = "LIVE";
    boxes();
    render();
  }
  async seek(i) {
    const version = ++this.seekVersion;
    const frame = this.frames[i];
    const view = await this.sink.getCanvas(frame.timestamp);
    this.check();
    if (version !== this.seekVersion || this.phase === "working") return;
    if (!view) throw Error("codec");
    $("seek").value = i;
    this.preview(view.canvas, frame.faces, frame.at);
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
    if (this.camera && id && !this.visible.some((f) => f.id === id)) return;
    silence();
    this.paused = false;
    this.completed = false;
    this.id = id;
    this.level = 0;
    if (this.live && id) this.live.ctx.resume().catch((e) => this.fail(e));
    this.live?.select(id);
    this.ms = 0;
    if (!this.camera && id && !this.visible.some((f) => f.id === id))
      this.seek(
        this.frames.findIndex((f) => f.faces.some((x) => x.id === id)),
      ).catch((e) => this.fail(e));
    this.state();
  }
  progress(level, ms) {
    this.level = level;
    this.ms = ms;
    render();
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
  async run(preview = false) {
    if (this.camera || !this.id || this.busy) return;
    $("error").textContent = "";
    this.busy = true;
    this.phase = "working";
    this.level = 0;
    this.state();
    try {
      silence();
      const first = preview ? Number($("seek").value) : 0;
      const pcm = await extract(this, this.id, first, preview);
      this.check();
      addTrack(this.id, pcm, preview ? this.frames[first].at : undefined);
      if (preview)
        document
          .querySelector(".track audio")
          .play()
          .catch(() => {});
      this.completed = true;
      this.level = 1;
    } catch (e) {
      if (session === this) showError(e);
    } finally {
      if (session === this) {
        this.busy = false;
        this.phase = "ready";
        this.state();
      }
    }
  }
}
function end() {
  const s = session;
  session = null;
  if (s?.live)
    navigator.mediaDevices?.removeEventListener(
      "devicechange",
      s.devicesChanged,
    );
  s?.live?.close();
  s?.face?.close();
  s?.infer?.close();
  s?.input?.dispose();
  silence();
  $("sink").hidden = true;
  $("sink").disabled = false;
  $("sink").replaceChildren();
  $("enhance").checked = false;
  $("frame").width = 1;
  $("position").textContent = $("duration").textContent = "00:00";
  $("seek").value = 0;
  $("boxes").replaceChildren();
  cards();
  render();
}
function begin(file) {
  end();
  $("error").textContent = "";
  $("screen").classList.toggle("mirror", !file);
  session = new Session(file);
  render();
  session.start();
}
$("file").onchange = (e) => {
  const file = e.target.files[0];
  if (file) begin(file);
  e.target.value = "";
};
$("pick").onclick = () => $("file").click();
$("camera").onclick = () => begin(null);
$("welcome").ondragover = (e) => {
  e.preventDefault();
  $("welcome").classList.add("drag");
};
$("welcome").ondragleave = () => $("welcome").classList.remove("drag");
$("welcome").ondrop = (e) => {
  e.preventDefault();
  $("welcome").classList.remove("drag");
  if (e.dataTransfer.files.length) begin(e.dataTransfer.files[0]);
};
$("seek").oninput = () => {
  const s = session;
  s.seek(+$("seek").value).catch((e) => s.fail(e));
};
$("stop").onclick = end;
$("clear").onclick = () => session.select(null);
$("run").onclick = () => session.run();
$("sample").onclick = () => session.run(true);
$("enhance").onchange = () => {
  const s = session;
  s.enhance = $("enhance").checked;
  s.ms = 0;
  s.completed = false;
  s.level = 0;
  silence();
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
