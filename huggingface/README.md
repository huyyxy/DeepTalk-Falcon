---
license: apache-2.0
base_model: JusperLee/Falcon
tags:
  - audio-visual-target-speaker-extraction
  - av-tse
  - target-speaker-extraction
  - speech-separation
  - audio-visual
  - onnx
  - audio-visual-speech-separation
  - onnxruntime
---
# DeepTalk-Falcon · Audio-Visual Target Speaker Extraction (AV-TSE) · 视听目标说话人提取

**在多人视频里选中一张脸，听清这个人说了什么。** DeepTalk-Falcon 利用目标人物的口型变化，从混合音频中提取与之对应的语音。你可以戴上耳机在浏览器里实时监听，也可以用 Python 从访谈或会议录像中导出单人的 WAV 音轨。

[浏览器体验](https://huyyxy.github.io/DeepTalk-Falcon/) · [源代码](https://github.com/huyyxy/DeepTalk-Falcon) · [Python 使用指南](https://github.com/huyyxy/DeepTalk-Falcon/blob/main/docs/offline.zh-CN.md)

## 从视频导出目标人声

准备好 Git、uv 和带同步声音的视频。下面的命令会安装项目、下载并校验 [v0.0.1 权重](https://huggingface.co/huyyxy/DeepTalk-Falcon/tree/main/v0.0.1)，然后扫描视频中的人脸。

```bash
git clone https://github.com/huyyxy/DeepTalk-Falcon.git
cd DeepTalk-Falcon
uv venv --python 3.11
uv pip install -e .
.venv/bin/python tools/download_models.py
.venv/bin/deeptalk-falcon meeting.mp4 --choose --out result
```

将 `meeting.mp4` 换成视频路径。查看 `result/` 中的人脸缩略图，在终端输入对应编号。例如输入 `1` 会导出 `speaker_1.wav`。音轨为 16 kHz 单声道 PCM16，与原视频等长，目标人物离开画面时保留静音，方便放回原时间线。

## 权重与推理

本仓库提供 Falcon Small 的两张 ONNX 计算图。每次推理处理 2 秒同步音视频，单独输入音频无法指定目标人物。

| 文件 | 作用 |
| --- | --- |
| `Pikachu` | InspireFace 人脸资源包，供应用定位和跟踪目标 |
| `falcon_visual.onnx` | 将 50 帧 88 × 88 的灰度口型图像编码为视觉特征 |
| `falcon_separator.onnx` | 结合视觉特征和混合音频频谱，估计目标语音频谱 |
| `manifest.json` | 记录张量接口、模型参数和文件校验值 |

应用负责音频的短时傅里叶变换和逆变换。直接调用分离器时，输出还需要转换成波形。详见[转换与验证记录](https://github.com/huyyxy/DeepTalk-Falcon/blob/main/docs/onnx-validation.zh-CN.md)。

## 使用边界与许可

侧脸、遮挡、音画不同步或跟踪错误都可能造成漏音或串音。多人同时说话时，建议对照原片试听。若只需标出谁在说话，可使用 [DeepTalk-ASD](https://huggingface.co/huyyxy/DeepTalk-ASD)。

两张 ONNX 图由 [JusperLee/Falcon](https://huggingface.co/JusperLee/Falcon) 的预训练权重转换而来，沿用 [Apache 2.0](https://huggingface.co/huyyxy/DeepTalk-Falcon/blob/main/v0.0.1/LICENSE-Falcon)。使用或再分发 InspireFace 资源前，请单独核对[第三方条款](https://github.com/huyyxy/DeepTalk-Falcon/blob/main/web/notices/SOURCES.txt)。仅处理已获授权的音视频。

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

人脸检测、跟踪和身份匹配使用 [InspireFace](https://github.com/HyperInspire/InspireFace) SDK 及其 Pikachu 模型包。以下为软件和模型的 BibTeX 引用，模型文件的 SHA-256 见[校验清单](https://github.com/huyyxy/DeepTalk-Falcon/blob/main/weights/manifest.json)。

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
