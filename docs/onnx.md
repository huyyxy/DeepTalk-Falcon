# ONNX 模型使用指南

本文档面向直接集成 Falcon Small ONNX 模型（Python / C++ / Rust / Web / 移动端）的开发者。两张计算图均为静态图（ONNX opset 17 / FP32），不依赖 PyTorch；音频 STFT / iSTFT 与口型裁剪由宿主应用完成。

---

## 1. 模型下载与校验

使用标准库脚本一键下载至 `weights/` 并校验 SHA-256（重复执行自动复用已校验文件）：

```sh
python3 tools/download_models.py
```

| 文件 | 作用 | 大小 | 下载地址 |
| --- | --- | ---: | --- |
| `falcon_visual.onnx` | 视觉口型编码器 | 44.8 MB | [Hugging Face](https://huggingface.co/huyyxy/DeepTalk-Falcon/resolve/main/v0.0.1/falcon_visual.onnx) |
| `falcon_separator.onnx` | 视听目标语音分离器 | 2.6 MB | [Hugging Face](https://huggingface.co/huyyxy/DeepTalk-Falcon/resolve/main/v0.0.1/falcon_separator.onnx) |
| `Pikachu` | InspireFace 人脸检测/跟踪资源包（可选） | 16.8 MB | 随脚本自动下载 |

完整 SHA-256 与超参数见 [`weights/manifest.json`](../weights/manifest.json)，模型权重沿用上游 [Apache 2.0 许可](../weights/LICENSE-Falcon)。

---

## 2. 张量接口规范

每次推理处理 **2 秒**同步音视频（`16 kHz` 单声道音频 + `25 fps` 灰度口型序列）。

### 2.1 视觉编码器 `falcon_visual.onnx`

| 方向 | 名称 | 形状 | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| Input | `mouth` | `[1, 1, 50, 88, 88]` | `float32` | 50 帧归一化灰度口型图 |
| Output | `visual` | `[1, 512, 50]` | `float32` | 50 帧视觉特征向量 |

> **说明**：Web 端在构建时由 [`web/visual.mjs`](../web/visual.mjs) 将 `mouth` 重写为动态帧数 `[N, 5, 88, 88]`（等价 5 通道 2D 卷积）以支持相邻窗口特征缓存；原始 `weights/falcon_visual.onnx` 保持静态 50 帧接口不变。

### 2.2 视听分离器 `falcon_separator.onnx`

| 方向 | 名称 | 形状 | 类型 | 说明 |
| --- | --- | --- | --- | --- |
| Input | `spectrum` | `[1, 3, 251, 129]` | `float32` | 混合音频 STFT 特征（实部、虚部、幅度） |
| Input | `visual` | `[1, 512, 50]` | `float32` | `falcon_visual.onnx` 输出的视觉特征 |
| Output | `target` | `[1, 2, 252, 129]` | `float32` | 目标人声复数频谱（实部、虚部） |

---

## 3. 前处理与后处理规范

在自研 C++ / Rust / 移动端管线中复现推理时，请严格对齐以下参数（参考实现见 [`src/deeptalk_falcon/runtime.py`](../src/deeptalk_falcon/runtime.py) 与 [`web/src/dsp.js`](../web/src/dsp.js)）：

1. **口型预处理（25 fps × 2 s = 50 帧）**
   - 根据双眼/双嘴角定位口部中心与尺度，裁剪 `96 × 96` 灰度图，再中心裁剪为 `88 × 88`。
   - 按 `float32` 归一化：`(pixel / 255.0 - 0.421) / 0.165`。
2. **音频 STFT（16 kHz × 2 s = 32,000 样本）**
   - 单声道 `float32`，范围 `[-1, 1]`。
   - 两端各做 **128 点反射填充（reflect padding）**，使用 **256 点周期 Hann 窗**、**帧移 128 点**，得到 `251 × 129` 复数频谱。
   - 沿通道维堆叠 3 个通道：`[Re, Im, sqrt(Re² + Im² + 2⁻²³)]`，得到 `[1, 3, 251, 129]`。
3. **目标波形还原（iSTFT）**
   - 取 `target`（`[1, 2, 252, 129]`）的实部与虚部，逐帧做 256 点逆实数 FFT 并使用相同 Hann 窗重叠相加（OLA）。
   - 跳过左端 128 点填充，截取 **32,000 点**（2 秒）；流式拼接时通常保留右端 80 ms 余量，并对相邻块做 20 ms 线性交叉淡化。

---

## 4. 最小 Python 推理示例

### 4.1 使用内置封装 `Falcon`

```python
import numpy as np
from deeptalk_falcon import Falcon

model = Falcon("weights")
audio = np.zeros(32000, dtype=np.float32)       # 16 kHz 单声道 2 秒
mouth = np.full((50, 96, 96), 107, dtype=np.uint8)  # 25 fps 灰度口型 50 帧
target = model.infer(audio, mouth)              # 输出 shape: (32000,) float32
```

### 4.2 直接调用 ONNX Runtime

```python
import numpy as np
import onnxruntime as ort

vis = ort.InferenceSession("weights/falcon_visual.onnx", providers=["CPUExecutionProvider"])
sep = ort.InferenceSession("weights/falcon_separator.onnx", providers=["CPUExecutionProvider"])

mouth = np.zeros((1, 1, 50, 88, 88), dtype=np.float32)
spectrum = np.zeros((1, 3, 251, 129), dtype=np.float32)

visual_feat = vis.run(["visual"], {"mouth": mouth})[0]
target_spec = sep.run(["target"], {"spectrum": spectrum, "visual": visual_feat})[0]
# target_spec.shape == (1, 2, 252, 129)，再经 iSTFT 还原为 32000 点波形
```

---

## 5. 校验与从上游权重重新转换

仅在验证模型一致性或修改转换逻辑时需要：

```sh
# 数值与形状自检（CPU）
PYTHONPATH=src .venv/bin/python tests/verify.py

# 浏览器 ORT Web 数值对照（相对 L2 误差 < 2e-6）
PYTHONPATH=src .venv/bin/python tests/verify.py --web-dist web/node_modules/onnxruntime-web/dist

# 从上游 JusperLee/Falcon 权重重新导出 ONNX（无需 PyTorch）
uv pip install -r tools/onnx/requirements.txt
.venv/bin/python tools/onnx/download.py
.venv/bin/python tools/onnx/convert.py
```

`convert.py` 通过白名单直接读取上游权重归档并重建静态图（662 个参数条目中使用视觉 117 个、分离 502 个，排除 43 个训练期计数器/未用层），输出确定性 ONNX 并自动更新 `weights/manifest.json`。
