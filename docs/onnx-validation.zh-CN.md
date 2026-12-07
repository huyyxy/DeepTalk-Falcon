# Falcon Small 转换与推理验证

本文记录原始 ONNX 图的转换和数值验证。只需运行项目时，按 [README](../README.md#准备模型) 下载模型即可。浏览器构建会改写视觉图，相关测试见 [Web 性能与串音验证](web-performance.zh-CN.md)。

## 模型文件

| 文件 | 大小 | FP32 张量形状 |
| --- | ---: | --- |
| [视觉编码器](https://huggingface.co/huyyxy/DeepTalk-Falcon/resolve/main/v0.0.1/falcon_visual.onnx) | 44,787,901 字节 | mouth [1,1,50,88,88] → visual [1,512,50] |
| [视听分离器](https://huggingface.co/huyyxy/DeepTalk-Falcon/resolve/main/v0.0.1/falcon_separator.onnx) | 2,582,333 字节 | spectrum [1,3,251,129] 和 visual [1,512,50] → target [1,2,252,129] |

[模型清单](../weights/manifest.json)记录 SHA-256、参数、接口和排除项。两张图采用 ONNX opset 17、IR 9。原始权重来自 [JusperLee/Falcon 固定快照](https://huggingface.co/JusperLee/Falcon/tree/e50af93425c65dfabf15a7f6ea62991c5b632838)，结构依据 [Falcon Studio a591f63](https://github.com/JusperLee/Falcon/tree/a591f6378a590bab6e1c8c293d00ff148ac025b6/studio)。沿用上游 [Apache 2.0 许可](../weights/LICENSE-Falcon)。本项目将原始网络重建为静态计算图，并将 STFT 和逆变换移到图外。

转换程序先核验固定归档的 SHA-256，再通过受限读取器把张量直接映射为 NumPy 数组。归档中的类型名只用于匹配白名单。662 个状态条目中，视觉图使用 117 个，分离图使用 502 个。其余 43 个包括 21 个批归一化计数器、7 个训练投影头条目和 15 个上游前向未调用的 concat_layers.2 条目。两张图通过 ONNX 完整检查，重复转换的 SHA-256 一致。从转换到验证均未安装或调用 PyTorch。

## 运行与复测

从仓库根目录运行。已按 README 安装 Python 包时，直接执行最后一行。只验证底层模型时可用以下最小环境。

```sh
uv venv --python 3.11
uv pip install -r requirements.txt
python3 tools/download_models.py
PYTHONPATH=src .venv/bin/python tests/verify.py
```

### 单窗推理

以下示例用静音检查形状。只安装最小依赖时，用 `PYTHONPATH=src .venv/bin/python` 启动解释器。实际输入为同步的 16 kHz 单声道 float32 音频和 25 fps 灰度口型图。

```python
import numpy as np
from deeptalk_falcon import Falcon

model = Falcon("weights")
audio = np.zeros(32000, dtype=np.float32)
mouth = np.full((50, 96, 96), 107, dtype=np.uint8)
target = model.infer(audio, mouth)
assert target.shape == (32000,)
```

### 浏览器数值对照

安装桌面版 Chrome 和 [Web 依赖](../README.md#web)后，直接复用 Web 项目锁定的 ONNX Runtime Web。此测试无需启动本地服务。

```sh
uv pip install playwright
PYTHONPATH=src .venv/bin/python tests/verify.py --web-dist web/node_modules/onnxruntime-web/dist
```

### 会议样例对照

脚本将 [Falcon 会议样例](https://cslikai.cn/Falcon/)和 OpenCV Zoo 的 YuNet 下载到 `.validation/` 并校验哈希。

```sh
uv pip install scipy==1.15.3 opencv-python==4.11.0.86
python3 tests/fetch_meeting.py
PYTHONPATH=src .venv/bin/python tests/meeting.py
```

### 从原始权重重新构建

仅在修改模型转换逻辑时需要。[转换工具](../tools/onnx/convert.py)会重新写入 `weights/` 下的两张图和 `manifest.json`。

```sh
uv pip install -r tools/onnx/requirements.txt
.venv/bin/python tools/onnx/download.py
.venv/bin/python tools/onnx/convert.py
```

## 实测结果与边界

Apple M5，NumPy 1.26.4，ONNX 1.21.0，ONNX Runtime 和 ONNX Runtime Web 1.23.2，Chrome 158。用固定随机输入对比同一组预处理张量。CPU 验证还覆盖频谱往返、静音、口型反转、重复运行及波形长度。

| 指标 | 结果 |
| --- | ---: |
| CPU 4 线程预热后 5 次完整推理中位耗时 | 284.3 ms |
| Chrome 单线程 WASM 单次两图耗时，不含图外处理 | 1,646.4 ms |
| 视觉特征相对 L2 误差 | 2.25 × 10⁻⁷ |
| 目标频谱相对 L2 误差 | 1.14 × 10⁻⁶ |
| 静音输入输出峰值 | 3.48 × 10⁻⁶ |

为降低浏览器长序列浮点累加误差，归一化按维度依次求均值。相对误差以 CPU 输出范数为分母。这些耗时只覆盖单窗推理。连续回放结果见 [Python 实时流](streaming.zh-CN.md#本机实测)。

会议样例取前 20 秒的左声道，以 YuNet 双嘴角定位，按脸宽平滑裁剪。10 个互不重叠的 2 秒窗口连续拼接。与官方 falcon.wav 的 Pearson 波形相关系数如下。

| 对照 | 相关系数 |
| --- | ---: |
| 原混音 | 0.6814 |
| 同步口型的 ONNX 输出 | 0.9296 |
| 口型循环错移 10 秒的 ONNX 输出 | 0.4213 |

该对照表明模型对同步口型有响应。官方演示输出与独立干净人声有区别，口型裁剪和分窗也可能不同。不能由此推断分离准确率、SI-SDR 改善量或与上游逐样本等价。测试没有验证多人 ID 跟踪。
