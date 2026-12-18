const text = {
  clockStopped: [
    "音频设备时钟已停止，请检查输入和输出设备后重新开启摄像头。",
    "Audio clock stalled. Check input and output devices and reopen the camera.",
  ],
  enhance: ["双人串音抑制", "Reduce two-speaker bleed"],
  dominant: [
    "目标声占主导，本窗保留原分离结果",
    "Dominant target · single pass",
  ],
  activeDual: ["正在对照两人口型，延迟较高", "Using both faces · higher delay"],
  needDual: [
    "两人持续同框时生效，延迟较高",
    "Requires two stable faces · higher delay",
  ],
  stalls: ["补缓冲", "Rebuffers"],
  infer: ["推理", "Inference"],
  delay: ["延迟", "Delay"],
  lead: [
    "点击画面中的人脸，通过耳机实时听取这个人的声音。",
    "Select a face to hear their voice live through your headphones.",
  ],
  local: ["仅在本机处理", "Processed on this device"],
  localShort: ["本机处理", "On-device"],
  headphones: ["请先戴好耳机", "Put on headphones first"],
  tip: [
    "将音频输出切到耳机，调低音量，避免扬声器啸叫。",
    "Select headphones as your output and lower the volume to prevent feedback.",
  ],
  camera: ["开启实时监听", "Start live listening"],
  faces: ["人物列表", "People"],
  clear: ["取消选择", "Deselect"],
  empty: ["暂无人物", "No people yet"],
  emptyHint: ["识别到的人脸将在这里显示", "Detected faces will appear here."],
  route: ["请戴耳机，避免扬声器啸叫", "Wear headphones to prevent feedback"],
  outputDevice: ["系统音频输出", "System audio output"],
  defaultSink: ["系统默认输出", "System default"],
  sinkError: [
    "无法切换输出，请检查耳机并重新选择。",
    "Could not switch output. Check your headphones and try again.",
  ],
  changedSink: [
    "音频设备已变化，请确认耳机输出后再继续监听。",
    "Audio devices changed. Check headphone output before resuming.",
  ],
  pause: ["暂停监听", "Pause listening"],
  resume: ["继续监听", "Resume listening"],
  paused: ["已暂停监听", "Paused"],
  preparing: ["正在分离人声", "Isolating voice"],
  selectLive: ["点击人脸框或人物卡开始监听", "Select a face or card to listen"],
  liveSource: ["摄像头与麦克风", "Camera and microphone"],
  liveTitle: ["实时人声监听", "Live voice isolation"],
  endLive: ["结束监听", "End listening"],
  inView: ["画面中", "In view"],
  idle: ["开启监听后，点击人脸即可收听", "Start listening, then select a face"],
  load: ["正在加载本地模型…", "Loading local models…"],
  locked: ["已锁定", "Locked"],
  person: ["人物", "Person"],
  waiting: ["等待人物返回", "Waiting for return"],
  skip: ["跳窗", "Skipped"],
  slow: [
    "推理慢于输出步长，监听可能断续",
    "Slow inference may interrupt playback.",
  ],
  device: ["设备已断开", "Device disconnected"],
  denied: [
    "请检查摄像头和麦克风权限。",
    "Check camera and microphone permissions.",
  ],
  cameraName: ["摄像头 · 镜像", "Camera · Mirrored"],
  listen: ["正在监听", "Listening to"],
  meterLabel: ["输出电平", "Output level"],
  step1: ["佩戴耳机并开启摄像头", "Put on headphones & start"],
  step2: ["画面中自动识别人像", "Faces appear automatically"],
  step3: ["点击任意人脸隔离人声", "Click any face to isolate"],
  loadModels: ["正在加载本地模型", "Loading local models"],
  loadWarmup: ["正在预热推理引擎", "Warming up inference engine"],
  loadCamera: ["正在开启摄像头与麦克风", "Opening camera & microphone"],
  loaderNote: [
    "首次加载会在本机浏览器缓存模型，后续启动将明显加快。",
    "Models cache locally in your browser for faster subsequent starts.",
  ],
  modelFace: ["人脸检测模型", "Face detector"],
  modelVisual: ["视觉唇动模型", "Visual encoder"],
  modelSep: ["人声分离模型", "Voice separator"],
  stageWait: ["等待中", "Waiting"],
  stageInit: ["初始化中…", "Initializing…"],
  stageReady: ["已就绪", "Ready"],
  micWave: ["麦克风输入 · 10s", "Mic input · 10s"],
  outWave: ["耳机输出 · 10s", "Headphone output · 10s"],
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
