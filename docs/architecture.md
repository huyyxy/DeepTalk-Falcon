# 系统架构与源码导航

DeepTalk-Falcon 在 Python 端与 Web 端共享同一套 Falcon Small ONNX 模型和 InspireFace 人脸跟踪逻辑，两端各自维护会话状态、音频环形缓冲与推理调度，不依赖远程推理服务。

---

## 1. 端到端处理管线

```text
视频帧 ──→ 人脸检测 & ID 匹配 ──→ 按 ID 裁剪口型 (96×96 → 88×88) ──→ 视觉编码器 (falcon_visual) ──┐
                                                                                                    ├──→ 分离器 (falcon_separator) ──→ iSTFT + 20 ms 淡化拼接 ──→ 目标人声
音频流 ──→ 16 kHz 单声道混音 ──→ 2 s 窗口 (32,000 样本) ──→ STFT (256/128, Hann) ──────────────────┘
```

---

## 2. 源码入口对照

| 模块职责 | Python 端 (`src/deeptalk_falcon/`) | Web 端 (`web/src/`) |
| --- | --- | --- |
| 入口与交互 | [`__main__.py`](../src/deeptalk_falcon/__main__.py)（CLI）、[`live.py`](../src/deeptalk_falcon/live.py)（摄像头演示） | [`index.html`](../web/src/index.html)、[`app.js`](../web/src/app.js)、[`style.css`](../web/src/style.css)、[`labels.js`](../web/src/labels.js) |
| 视觉动效与波形 | — | [`art.js`](../web/src/art.js)（待机声波 + 近 10 秒双路柱状波形） |
| 人脸跟踪与口型裁剪 | [`face.py`](../src/deeptalk_falcon/face.py) | [`face.js`](../web/src/face.js)（Worker）、[`media.js`](../web/src/media.js)、[`native/README.md`](../web/native/README.md) |
| 会话调度与流式播放 | [`offline.py`](../src/deeptalk_falcon/offline.py)、[`stream.py`](../src/deeptalk_falcon/stream.py) | [`live.js`](../web/src/live.js)、[`pcm-worklet.js`](../web/src/pcm-worklet.js) |
| 频谱变换与窗口拼接 | [`media.py`](../src/deeptalk_falcon/media.py) | [`dsp.js`](../web/src/dsp.js) |
| ONNX 推理与特征缓存 | [`runtime.py`](../src/deeptalk_falcon/runtime.py) | [`infer.js`](../web/src/infer.js)（Worker）、[`features.js`](../web/src/features.js) |
| 构建与模型工具 | [`tools/download_models.py`](../tools/download_models.py)、[`tools/onnx/convert.py`](../tools/onnx/convert.py) | [`web/build.mjs`](../web/build.mjs)、[`web/visual.mjs`](../web/visual.mjs)、[`web/serve.mjs`](../web/serve.mjs) |

---

## 3. 核心设计要点

### 3.1 时间对齐与窗口步长

- **统一时钟**：所有音视频对齐基于 16 kHz 音频采样位置。口型帧间隔 640 样本（40 ms / 25 fps），按采样位置查最近帧，避免固定取 12/13 帧导致的累积漂移。
- **Python 实时流**：默认每步输出 500 ms（8,000 样本），右侧预留 80 ms 上下文，相邻同目标块做 20 ms 交叉淡化；算力落后时自动合并或跳窗，并标记 `gap`。
- **Web 实时聚焦**：启动预热后根据设备推理耗时自适应步长（普通模式 400–1,280 ms，多脸同框至少 640 ms；双人增强模式 720–1,360 ms，右侧预留 120 ms）。

### 3.2 特征复用与双后端加速（Web）

- Falcon 视觉网络仅首层卷积跨时间（依赖连续 5 帧）。[`web/visual.mjs`](../web/visual.mjs) 在构建期将首层 3D 卷积改写为等价 5 通道 2D 卷积，使 [`features.js`](../web/src/features.js) 可以在会话版本与网格一致时复用相邻窗口的大部分视觉特征。
- 浏览器端视觉编码优先运行在 **WebGPU**（失败或出现非有限值自动回退 WASM），分离器固定运行在 **多线程 WASM**。

### 3.3 会话隔离与版本防串音

- 切换目标、取消选择、跟丢或重获人脸时，Python 端递增 `generation`、Web 端递增 `version`，立即丢弃在途过期推理结果并停止已排队的旧音频播放节点。
- Web 端勾选 **减少旁边人声干扰** 且画面恰好两人稳定同框时，若目标估计能量低于混音的 80%，会额外对另一人做一次分离并用残余幅度对目标频谱施加有界增益抑制（保留目标相位）。

---

## 4. 已知边界

- **身份范围**：人脸整数 ID 仅在当前会话内有效，超 60 秒未见自动过期。
- **声学边界**：严重侧脸、口部遮挡、音画不同步或多人紧邻重叠发言时，仍可能出现漏音或串音；目标离开画面期间输出静音。
- **Web 音频时钟**：浏览器端需戴耳机避免扬声器回声啸叫；部分系统音频设备切换时会自动暂停输出以防意外外放。
