# DeepTalk-Falcon

根据指定人脸的口型，从多人混音中提取目标语音。Python 和浏览器都在本地运行 Falcon Small，使用 ONNX Runtime，无需 PyTorch。

| 任务 | 入口 | 输出 |
| --- | --- | --- |
| [从视频提取语音](docs/offline.zh-CN.md) | `deeptalk-falcon` 或 `open_file()` | 每人一个与原音轨等长的 WAV |
| [接入实时音视频](docs/streaming.zh-CN.md) | `open_stream()` 或 `deeptalk-falcon-live` | 带时间位置和状态的 PCM 块，摄像头演示可监听、录音 |
| [在浏览器监听](docs/web.zh-CN.md) | [在线演示](https://huyyxy.github.io/DeepTalk-Falcon/) 或本地静态页面 | 实时播放，不保存录音 |

目标离开画面后，对应时段静音。遮挡、音画不同步或多人同时说话时可能串音。

## 准备模型

从仓库根目录运行。Python 和 Web 共用这一步，只需 Python 3.10+ 标准库。

```sh
python3 tools/download_models.py
```

脚本将两份 ONNX 模型和 InspireFace 的 Pikachu 资源下载到 `weights/`，按[清单](weights/manifest.json)校验 SHA-256。重复运行会复用校验通过的文件。

## Python

在仓库根目录用 uv 安装开发版。已有虚拟环境可跳过第一行。

```sh
uv venv --python 3.11
uv pip install -e .
```

将 `meeting.mp4` 换成带音轨的视频，运行以下命令选人导出。

```sh
.venv/bin/deeptalk-falcon meeting.mp4 --choose --out result
```

打开 `result/face_*.jpg` 确认人脸，在终端输入对应 ID。例如输入 `1` 会生成 `result/speaker_1.wav`。接入实时流可直接调用 [`open_stream()`](docs/streaming.zh-CN.md#python-接口)。[摄像头演示](docs/streaming.zh-CN.md#摄像头演示)另需安装 `realtime` 依赖。

## Web

需要 Node.js 22+ 和 npm。只运行 Web 时可跳过 Python 包安装。

```sh
npm --prefix web ci
npm --prefix web run build
npm --prefix web start
```

用桌面版 Chrome 打开[本地页面](http://127.0.0.1:8173/)。戴好耳机，点击「开启实时监听」，允许访问摄像头和麦克风，再点击人脸。修改 `web/src/` 后重新构建并刷新页面。

## 开发与测试

完成对应端的依赖安装后，从仓库根目录运行。

```sh
# Python
uv pip install pytest scipy
.venv/bin/python -m pytest -q

# Web
npm --prefix web test
```

未准备[双人样例](docs/offline.zh-CN.md#双人测试样例)时，pytest 会跳过相关集成测试。

- [架构与源码入口](docs/architecture.zh-CN.md) · [模型转换与验证](docs/onnx-validation.zh-CN.md)
- [Web 测试与部署](docs/web.zh-CN.md) · [延迟与串音测量](docs/web-performance.zh-CN.md) · [English Web guide](web/README.md)
- [多人提取与换人评测](docs/aiui-falcon-evaluation.zh-CN.md) · [CPU 加速对照](evaluation/aiui/cpu/README.md) · [Web 8 ms 步长实验](evaluation/web-monitor/paper-gap/README.md)
- [Falcon 许可](weights/LICENSE-Falcon) · [第三方资源来源](web/notices/SOURCES.txt)

## 引用

本项目使用 [Falcon](https://github.com/JusperLee/Falcon) 的模型和权重。若在研究中使用，请引用原论文。

```bibtex
@inproceedings{sang2026falcon,
  title     = {Efficient Streaming Audio-Visual Target Speaker Extraction for Real-World Acoustic Scenes},
  author    = {Sang, Wendi and Li, Kai and Li, Yifan and Huang, Jianqiang and Hu, Xiaolin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

人脸检测、跟踪和身份匹配使用 [InspireFace](https://github.com/HyperInspire/InspireFace) SDK 及其 Pikachu 模型包。以下为软件和模型的 BibTeX 引用，模型文件的 SHA-256 见[校验清单](weights/manifest.json)。

```bibtex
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
