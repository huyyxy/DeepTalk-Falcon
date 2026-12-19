# DeepTalk-Falcon

**点选画面中的某个人，过滤周围杂音，只听清 TA 的声音。**

DeepTalk-Falcon 是基于 [Falcon Small](https://github.com/JusperLee/Falcon) 的本地视听目标说话人提取（AV-TSE）实现，使用 **ONNX Runtime**（无需 PyTorch），同时提供 **ONNX 模型接口**、**Python CLI / SDK** 与 **浏览器端实时聚焦 Web App**。

> [在线体验（GitHub Pages）](https://huyyxy.github.io/DeepTalk-Falcon/) · [ONNX 模型指南](docs/onnx.md) · [Python CLI / SDK](docs/python-sdk.md) · [Web 开发指南](docs/web-dev.md) · [系统架构](docs/architecture.md)

---

## 核心能力与入口

| 角色 / 场景 | 入口 | 输出 | 文档 |
| --- | --- | --- | --- |
| **直接使用 ONNX 模型** | `falcon_visual.onnx` + `falcon_separator.onnx` | 目标人声 16 kHz 波形 / 复数频谱 | [ONNX 模型使用指南](docs/onnx.md) |
| **Python 视频离线导出** | `deeptalk-falcon` / `open_file()` | 按人脸 ID 导出的等长 16 kHz WAV | [Python CLI 与 SDK](docs/python-sdk.md) |
| **Python 实时流接入** | `open_stream()` / `deeptalk-falcon-live` | 带状态与时间戳的 PCM 块流 | [Python CLI 与 SDK](docs/python-sdk.md#32-实时流接口-open_stream) |
| **浏览器实时人声聚焦** | [在线演示](https://huyyxy.github.io/DeepTalk-Falcon/) 或 `web/dist/` | 本地 WebGPU + WASM 实时聚焦播放 | [Web 开发与部署](docs/web-dev.md) |

---

## 快速开始

### 1. 下载模型（Python / Web / ONNX 共用）

只需 Python 3.10+ 标准库，自动下载两份 ONNX 模型与 InspireFace `Pikachu` 资源包到 `weights/` 并校验 SHA-256：

```sh
python3 tools/download_models.py
```

### 2. 运行 Python 离线导出

```sh
uv venv --python 3.11
uv pip install -e .
.venv/bin/deeptalk-falcon meeting.mp4 --choose --out result
```

查看 `result/face_*.jpg` 确认编号，在终端输入 ID 即可导出 `result/speaker_<id>.wav`。实时摄像头演示与流式 API 见 [Python CLI 与 SDK 指南](docs/python-sdk.md)。

### 3. 运行 Web 实时聚焦（Node.js 22+）

```sh
npm --prefix web ci
npm --prefix web run build
npm --prefix web start
```

用桌面版 Chrome 打开 `http://127.0.0.1:8173/`，戴好耳机后点击 **开启实时聚焦** 即可体验。

---

## 文档目录

- **[ONNX 模型使用指南](docs/onnx.md)** — 模型下载校验、输入输出张量规范、STFT/iSTFT 与口型预处理公式、最小推理代码与上游权重重导出。
- **[Python CLI 与 SDK 指南](docs/python-sdk.md)** — 离线导出、实时摄像头演示、`open_file()` / `open_stream()` API 速查与 `AudioChunk` 状态约定。
- **[Web 开发、测试与部署](docs/web-dev.md)** — 本地构建循环、单元/端到端测试、跨源隔离配置与 GitHub Pages 发布流程（[English guide](web/README.md)）。
- **[系统架构与源码导航](docs/architecture.md)** — 端到端处理管线、Python/Web 源码入口对照、自适应步长与特征复用机制及已知边界。
- **[InspireFace WASM 运行时](web/native/README.md)** — 浏览器端人脸跟踪原生桥接重编译说明。

---

## 开发测试

```sh
# Python 单元测试
uv pip install pytest scipy
.venv/bin/python -m pytest -q

# Web 单元测试
npm --prefix web test
```

---

## 许可与引用

- 模型权重与架构源自 [JusperLee/Falcon](https://github.com/JusperLee/Falcon)，沿用 [Apache 2.0 许可](weights/LICENSE-Falcon)。
- 人脸检测与跟踪使用 [InspireFace](https://github.com/HyperInspire/InspireFace) 及其 `Pikachu` 模型包，第三方组件声明见 [`web/notices/SOURCES.txt`](web/notices/SOURCES.txt)。

```bibtex
@inproceedings{sang2026falcon,
  title     = {Efficient Streaming Audio-Visual Target Speaker Extraction for Real-World Acoustic Scenes},
  author    = {Sang, Wendi and Li, Kai and Li, Yifan and Huang, Jianqiang and Hu, Xiaolin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}

@misc{jusperlee_falcon,
  author = {Sang, Wendi and Li, Kai and Li, Yifan and Huang, Jianqiang and Hu, Xiaolin},
  title  = {{Falcon}: Streaming Audio-Visual Target Speaker Extraction},
  url    = {https://github.com/JusperLee/Falcon},
  note   = {Pretrained weights: https://huggingface.co/JusperLee/Falcon}
}

@misc{hyperinspire_inspireface,
  author = {{HyperInspire}},
  title  = {{InspireFace}: Cross-Platform Face Recognition SDK},
  url    = {https://github.com/HyperInspire/InspireFace}
}

@misc{hyperinspire_pikachu,
  author = {{HyperInspire}},
  title  = {{Pikachu}: Model Pack for {InspireFace}},
  url    = {https://github.com/HyperInspire/InspireFace#preparation},
  note   = {Model pack version 4.0}
}
```
