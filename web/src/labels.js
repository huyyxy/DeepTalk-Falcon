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
  dualFile: [
    "两人同框时额外推理，导出更慢",
    "Extra inference when two faces are visible",
  ],
  stalls: ["补缓冲", "Rebuffers"],
  infer: ["推理", "Inference"],
  delay: ["延迟", "Delay"],
  sample: ["从当前位置试听 5 秒", "Preview 5s from playhead"],
  preview: ["试听", "Preview"],
  title: ["目标人声提取", "Voice isolation"],
  lead: [
    "点击画面中的人脸，通过耳机实时听取这个人的声音。",
    "Select a face to hear their voice live through your headphones.",
  ],
  fileLead: [
    "选中视频中的人脸，试听或下载分离后的人声。",
    "Select a face to preview or download their isolated voice.",
  ],
  local: ["仅在本机处理", "Processed on this device"],
  source: ["视频源", "Video source"],
  stop: ["结束会话", "End session"],
  drop: ["请先戴好耳机", "Put on headphones first"],
  tip: [
    "将音频输出切到耳机，调低音量，避免扬声器啸叫。",
    "Select headphones as your output and lower the volume to prevent feedback.",
  ],
  pick: ["选择视频文件", "Open video"],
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
  output: ["提取结果", "Isolated speech"],
  hint: [
    "提取完成后，可在这里试听并下载音频。",
    "Listen to and download your results here.",
  ],
  run: ["提取语音", "Extract voice"],
  idle: ["开启监听后，点击人脸即可收听", "Start listening, then select a face"],
  load: ["正在加载本地模型…", "Loading local models…"],
  scan: ["正在识别人脸", "Scanning faces"],
  choose: ["点击人脸框或人物卡选择目标", "Click a face or a card to select"],
  locked: ["已锁定", "Locked"],
  person: ["人物", "Person"],
  waiting: ["等待人物返回", "Waiting for return"],
  working: ["正在提取", "Extracting"],
  done: ["提取完成", "Complete"],
  save: ["下载 WAV", "Download WAV"],
  skip: ["跳窗", "Skipped"],
  slow: [
    "推理慢于输出步长，建议使用文件模式",
    "Slow inference. Try file mode.",
  ],
  codec: [
    "无法解码音视频，请换用受支持的编码或 Python 文件接口。",
    "Cannot decode media. Try another codec or the Python file API.",
  ],
  long: [
    "浏览器版支持最长 30 分钟，请用 Python 处理更长文件。",
    "Use the Python API for files over 30 minutes.",
  ],
  device: ["设备已断开", "Device disconnected"],
  denied: [
    "请检查摄像头和麦克风权限。",
    "Check camera and microphone permissions.",
  ],
  none: ["没有检测到可用的人脸", "No usable faces found"],
  ready: ["准备就绪", "Ready"],
  cameraName: ["摄像头 · 镜像", "Camera · Mirrored"],
  listen: ["正在监听", "Listening to"],
  close: ["移除", "Remove"],
};
export let lang = localStorage.getItem("falcon.lang") === "en" ? 1 : 0;
export const t = (k) => text[k]?.[lang] ?? k;
export function toggle() {
  lang = 1 - lang;
  localStorage.setItem("falcon.lang", lang ? "en" : "zh");
}
export function translate() {
  document.documentElement.lang = lang ? "en" : "zh-CN";
  document.title = "DeepTalk Falcon · " + t("title");
  document
    .querySelectorAll("[data-t]")
    .forEach((n) => (n.textContent = t(n.dataset.t)));
  document.getElementById("lang").textContent = lang ? "中文" : "EN";
}
