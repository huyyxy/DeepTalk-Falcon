const text = {
  clockStopped: [
    "音频设备连接中断，请检查麦克风和耳机后重新开启。",
    "Audio input stopped. Check your mic and headphones, then restart.",
  ],
  enhance: ["减少旁边人声干扰", "Block nearby voices"],
  dominant: [
    "当前目标声音清晰，已自动采用单路提取",
    "Voice is clear · standard mode",
  ],
  activeDual: [
    "正在结合两人口型过滤干扰（延迟稍高）",
    "Separating two speakers · slight extra delay",
  ],
  needDual: [
    "画面同时有两人时自动生效（延迟稍高）",
    "Kicks in when two people are on camera",
  ],
  stalls: ["补缓冲", "Rebuffers"],
  infer: ["推理", "Inference"],
  delay: ["延迟", "Delay"],
  lead: [
    "点选画面中的某个人，过滤周围杂音，在耳机里只听清 TA 的声音。",
    "Pick anyone on camera to tune out the room and hear just their voice.",
  ],
  local: ["仅在本机处理", "Runs on your device"],
  localShort: ["本机处理", "On-device"],
  headphones: ["开始前请先戴上耳机", "Put on headphones first"],
  tip: [
    "请将声音输出切到耳机并调低音量，避免扬声器外放产生回声或啸叫。",
    "Switch your output to headphones and turn the volume down to avoid feedback.",
  ],
  camera: ["开启实时聚焦", "Start listening"],
  faces: ["画面中的人", "People on camera"],
  clear: ["取消选择", "Deselect"],
  empty: ["尚未检测到人像", "No one on camera yet"],
  emptyHint: [
    "开启后，画面里出现的人会列在这里",
    "Start the camera to see everyone here.",
  ],
  route: [
    "请使用耳机收听，避免扬声器啸叫",
    "Wear headphones to avoid feedback",
  ],
  outputDevice: ["系统音频输出", "System output"],
  defaultSink: ["系统默认输出", "System default"],
  sinkError: [
    "无法切换输出，请检查耳机并重新选择。",
    "Couldn't switch audio output. Check your headphones and try again.",
  ],
  changedSink: [
    "检测到音频设备变化，请确认已切到耳机后再继续。",
    "Audio devices changed. Make sure headphones are selected before resuming.",
  ],
  pause: ["暂停输出", "Pause audio"],
  resume: ["恢复输出", "Resume audio"],
  paused: ["已暂停输出", "Audio paused"],
  preparing: ["正在提取声音", "Focusing voice"],
  selectLive: [
    "点选画面或列表中的人物，只听 TA 的声音",
    "Click anyone on screen to focus on their voice",
  ],
  liveView: ["实时画面", "Live camera"],
  starting: ["正在启动", "Starting"],
  mirror: ["镜像", "Mirror"],
  liveTitle: ["实时人声聚焦", "Live voice focus"],
  endLive: ["停止", "Stop"],
  inView: ["画面中", "On camera"],
  load: ["正在加载本地模型…", "Loading on-device models…"],
  locked: ["正在收听", "Focused"],
  person: ["人物", "Person"],
  waiting: ["人物暂时离开画面", "Stepped out of frame"],
  skip: ["跳窗", "Skipped"],
  slow: [
    "当前设备算力吃紧，声音可能略有卡顿",
    "Device is under heavy load; audio may stutter.",
  ],
  device: ["设备已断开", "Device disconnected"],
  denied: [
    "请检查摄像头和麦克风权限。",
    "Allow camera and mic access in your browser to continue.",
  ],
  listen: ["正在收听", "Listening to"],
  step1: ["戴好耳机，开启摄像头", "Put on headphones and start"],
  step2: ["画面自动框出每个人", "Faces appear automatically"],
  step3: ["点选某个人，只听 TA 的声音", "Click a face to focus on their voice"],
  loadModels: ["正在加载本地模型", "Loading on-device models"],
  loadWarmup: ["正在预热推理引擎", "Warming up audio engine"],
  loadCamera: ["正在开启摄像头与麦克风", "Starting camera & mic"],
  loaderNote: [
    "所有计算均在本机完成，首次加载后会缓存模型，下次打开更快。",
    "Everything stays on your device. Models are cached locally so next time starts faster.",
  ],
  modelFace: ["人脸检测模型", "Face tracking"],
  modelVisual: ["视觉唇动模型", "Visual speech model"],
  modelSep: ["人声分离模型", "Voice isolation model"],
  stageWait: ["等待中", "Waiting"],
  stageInit: ["初始化中…", "Initializing…"],
  stageReady: ["已就绪", "Ready"],
  micWave: ["麦克风收音 · 近10秒", "Mic input · 10s"],
  outWave: ["耳机人声 · 近10秒", "Focused voice · 10s"],
};
let lang = localStorage.getItem("falcon.lang") === "en" ? 1 : 0;
export const t = (k) => text[k]?.[lang] ?? k;
export function toggle() {
  lang = 1 - lang;
  localStorage.setItem("falcon.lang", lang ? "en" : "zh");
}
export function translate() {
  document.documentElement.lang = lang ? "en" : "zh-CN";
  document.title = "DeepTalk Falcon · " + t("liveTitle");
  document
    .querySelectorAll("[data-t]")
    .forEach((n) => (n.textContent = t(n.dataset.t)));
  document.getElementById("lang").textContent = lang ? "中文" : "EN";
}
