const text = {
  clockStopped: [
    "音频设备连接中断，请检查麦克风和耳机后重新开启。",
    "Audio stream stopped. Check your mic and headphones, then restart.",
  ],
  enhance: ["减少旁边人声干扰", "Reduce nearby voice bleed"],
  dominant: [
    "当前目标声音清晰，已自动采用单路提取",
    "Target voice is clear · single-pass mode",
  ],
  activeDual: [
    "正在结合两人口型过滤干扰（延迟稍高）",
    "Comparing both speakers · slightly higher delay",
  ],
  needDual: [
    "画面同时有两人时自动生效（延迟稍高）",
    "Activates when two people stay in view",
  ],
  stalls: ["补缓冲", "Rebuffers"],
  infer: ["推理", "Inference"],
  delay: ["延迟", "Delay"],
  lead: [
    "点选画面中的某个人，过滤周围杂音，在耳机里只听清 TA 的声音。",
    "Click anyone on camera to filter out background noise and hear only them in your headphones.",
  ],
  local: ["仅在本机处理", "Processed on this device"],
  localShort: ["本机处理", "On-device"],
  headphones: ["开始前请先戴上耳机", "Put on headphones first"],
  tip: [
    "请将声音输出切到耳机并调低音量，避免扬声器外放产生回声或啸叫。",
    "Route audio to headphones and lower the volume to prevent echo or feedback.",
  ],
  camera: ["开启实时聚焦", "Start voice focus"],
  faces: ["画面中的人", "People on camera"],
  clear: ["取消选择", "Deselect"],
  empty: ["尚未检测到人像", "No one detected yet"],
  emptyHint: [
    "开启后，画面里出现的人会列在这里",
    "People detected on camera will appear here.",
  ],
  route: [
    "请使用耳机收听，避免扬声器啸叫",
    "Use headphones to prevent feedback",
  ],
  outputDevice: ["系统音频输出", "System audio output"],
  defaultSink: ["系统默认输出", "System default"],
  sinkError: [
    "无法切换输出，请检查耳机并重新选择。",
    "Could not switch output. Check your headphones and try again.",
  ],
  changedSink: [
    "检测到音频设备变化，请确认已切到耳机后再继续。",
    "Audio devices changed. Confirm headphone output before resuming.",
  ],
  pause: ["暂停输出", "Pause audio"],
  resume: ["恢复输出", "Resume audio"],
  paused: ["已暂停输出", "Audio paused"],
  preparing: ["正在提取声音", "Isolating voice"],
  selectLive: [
    "点选画面或列表中的人物，只听 TA 的声音",
    "Click a face or person card to hear only them",
  ],
  liveView: ["实时画面", "Live camera"],
  starting: ["正在启动", "Starting"],
  mirror: ["镜像", "Mirror"],
  liveTitle: ["实时人声聚焦", "Live voice focus"],
  endLive: ["停止", "Stop"],
  inView: ["画面中", "In view"],
  idle: [
    "开启后，点选任意人物即可只听 TA 的声音",
    "Start first, then click anyone to hear only them",
  ],
  load: ["正在加载本地模型…", "Loading local models…"],
  locked: ["正在收听", "Focused"],
  person: ["人物", "Person"],
  waiting: ["人物暂时离开画面", "Waiting for return"],
  skip: ["跳窗", "Skipped"],
  slow: [
    "当前设备算力吃紧，声音可能略有卡顿",
    "Device is busy; audio may stutter.",
  ],
  device: ["设备已断开", "Device disconnected"],
  denied: [
    "请检查摄像头和麦克风权限。",
    "Check camera and microphone permissions.",
  ],
  cameraName: ["摄像头 · 镜像", "Camera · Mirrored"],
  listen: ["正在收听", "Listening to"],
  meterLabel: ["人声音量", "Voice level"],
  step1: ["戴好耳机，开启摄像头", "Put on headphones & start"],
  step2: ["画面自动框出每个人", "Everyone on camera is framed"],
  step3: ["点选某个人，只听 TA 的声音", "Click someone to hear only them"],
  loadModels: ["正在加载本地模型", "Loading local models"],
  loadWarmup: ["正在预热推理引擎", "Warming up inference engine"],
  loadCamera: ["正在开启摄像头与麦克风", "Opening camera & microphone"],
  loaderNote: [
    "所有计算均在本机完成，首次加载后会缓存模型，下次打开更快。",
    "Everything runs locally. Models cache after first load for faster starts.",
  ],
  modelFace: ["人脸检测模型", "Face detector"],
  modelVisual: ["视觉唇动模型", "Visual encoder"],
  modelSep: ["人声分离模型", "Voice separator"],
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
