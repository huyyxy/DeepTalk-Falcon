# 架构与源码入口

Python 和 Web 各自维护人脸 ID、音视频缓存和推理会话。Web 直接在浏览器中推理，静态服务器只分发文件。

```text
视频帧 → 跟踪人脸 → 按 ID 裁剪口型 → 视觉编码器 ─┐
                                               ├→ 分离器 → 逆频谱变换 → 拼接输出
音频包 → 16 kHz 单声道混音 → 短时傅里叶变换 ─────┘
```

## 从哪里改

| 关注点 | Python | Web |
| --- | --- | --- |
| 命令行、设备或页面交互 | [文件命令](../src/deeptalk_falcon/__main__.py)、[摄像头演示](../src/deeptalk_falcon/live.py) | [页面与设备](../web/src/app.js)、[预览绘制](../web/src/art.js) |
| 人脸检测、身份匹配与口型裁剪 | [face.py](../src/deeptalk_falcon/face.py) | [跟踪 Worker](../web/src/face.js)、[裁剪](../web/src/media.js)、[原生桥](../web/native/README.md) |
| 会话、选人和任务调度 | [工厂与文件索引](../src/deeptalk_falcon/offline.py)、[实时流](../src/deeptalk_falcon/stream.py) | [live.js](../web/src/live.js) |
| 时间对齐与窗口拼接 | [media.py](../src/deeptalk_falcon/media.py) | [音频采集](../web/src/pcm-worklet.js)、[dsp.js](../web/src/dsp.js) |
| ONNX 推理与预处理 | [runtime.py](../src/deeptalk_falcon/runtime.py) | [推理 Worker](../web/src/infer.js)、[特征缓存](../web/src/features.js)、[频谱变换](../web/src/dsp.js) |

## 会话与身份

`FalconExtractorFactory().create()` 加载模型。复用同一个提取器可以共享 ONNX 会话，每次调用 `open_file()` 或 `open_stream()` 都会创建独立的跟踪器。人脸 ID 只在当前会话内有效。

- [文件处理](offline.zh-CN.md)先扫描人脸并缓存音频。每次导出复用索引，重新解码视频，按所选 ID 裁剪口型。无法跟踪的区间补静音，保留音轨长度。
- [Python 实时流](streaming.zh-CN.md)同步跟踪人脸，后台线程执行分离。切换、取消、跟丢或重获目标都会更新 `generation`。外部播放器也要清掉旧版本的缓存。
- [Web 监听](web.zh-CN.md)由独立 Worker 跟踪和推理。`Live` 用 `version` 丢弃迟到的结果，切人时停止已排队的播放。版本检查能拦截旧任务，但模型仍可能保留同一段混音里的其他人声。

## 时间对齐与模型输入

按音频采样位置对齐两路输入。文件模式使用媒体时间戳。实时流的视频时间取采集时刻，音频时间取音频包结束时刻，两者须使用同一时钟。

| 每个 2 秒窗口 | 处理方式 |
| --- | --- |
| 音频 | 32,000 个单声道 float32 样本。两端各反射填充 128 点，用 256 点周期 Hann 窗，帧移 128 点，堆叠实部、虚部和幅度 |
| 口型 | 25 fps，共 50 张 96×96 灰度图。中心裁到 88×88，按 `(pixel / 255 - 0.421) / 0.165` 归一化 |
| 输出 | 分离器预测目标复频谱。逆变换后重叠相加，跳过左端 128 点，取 32,000 点，再截取当前窗口的有效部分 |

Python 通常每步输出 8,000 点（500 ms），预留 80 ms 后续音频，相邻预测交叉淡化 20 ms。每个口型帧间隔 640 点，半秒对应 12.5 帧。按采样位置查找最近帧可以避免每步固定取 12 或 13 帧造成的累积偏移。

Web 根据推理耗时调整步长。[构建脚本](../web/visual.mjs)将视觉图改为支持动态帧数，便于复用相邻窗口的视觉特征。原始模型保持不变。具体形状和数值对照见 [ONNX 验证](onnx-validation.zh-CN.md)，调度和缓存效果见 [Web 性能测试](web-performance.zh-CN.md)。
