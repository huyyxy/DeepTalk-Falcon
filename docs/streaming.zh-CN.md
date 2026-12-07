# DeepTalk-Falcon 实时语音提取

P2 在 Python 库中提供实时会话。人脸跟踪使用 InspireFace，本地 CPU 通过 ONNX Runtime 执行两张 Falcon Small 图。摄像头演示使用 OpenCV 窗口，浏览器交互见 [P3 Web 操作说明](web.zh-CN.md)。

## 运行摄像头演示

当前工作区已装好依赖和模型，从项目根目录执行最后一行即可。新环境请执行以下命令下载模型并启动演示。

```sh
uv venv --python 3.11
uv pip install -e '.[realtime]'
.venv/bin/python tools/download_models.py
.venv/bin/python tools/download_face.py
.venv/bin/deeptalk-falcon-live --monitor --record session-01
```

戴上耳机，允许程序访问摄像头和麦克风。点击画面中的人脸框锁定该人，绿色框表示选中。点击另一张脸切换，按 C 取消，按 Q 或 Esc 结束并排出录音尾段。左上角显示身份、跟踪状态、最近一次推理耗时和跳窗数。

- 省略 `--monitor` 时不播放声音。省略 `--record` 时不保存录音。两者都省略时可只看跟踪和推理状态。
- `--record` 接受尚不存在的目录。每次手动选人单独写一个文件，例如 `001_face_1.wav` 和 `002_face_2.wav`。同一人短暂离场仍属于同一个文件。切换前尚未交付的末段会被舍弃。
- 用 `--camera 1` 或 `--mic 2` 选择设备。用 `.venv/bin/python -m sounddevice` 查看音频设备编号。使用默认麦克风采样率，监听设备需支持 16 kHz 单声道输出。
- 默认读取源码目录的 weights。可用 `--model-dir` 指定包含两个 ONNX 文件、manifest.json 和 Pikachu 的目录。运行时不读取训练检查点。

## Python 接口

以下函数接收按时间交错到达的事件。视频时间为拍摄时刻，音频时间为该包结束时刻，单位均为秒。示例以单个 ID 为目标，应用可在用户点击时调用 select_face。

```python
from deeptalk_falcon import FalconExtractorFactory

extractor = FalconExtractorFactory().create()

def extract_live(events, target_id, consume):
    with extractor.open_stream() as session:
        for kind, frame, timestamp in events:
            if kind == "video":
                faces = session.append_video(frame, create_time=timestamp)
                if session.stats["face_id"] is None and any(
                    f.id == target_id for f in faces
                ):
                    session.select_face(target_id)
            elif kind == "audio":
                session.append_audio(frame, create_time=timestamp, sample_rate=16000)

            while (chunk := session.read_audio(timeout=0)) is not None:
                consume(chunk)

        session.flush()
        while (chunk := session.read_audio(timeout=0)) is not None:
            consume(chunk)
```

| 接口 | 行为 |
| --- | --- |
| `open_stream(max_pending=2, max_output=32)` | 新建独立的身份、时钟、队列和工作线程。提取器复用已有 ONNX 会话 |
| `append_video(frame, create_time)` | 同步执行跟踪，返回本帧人脸。支持 OpenCV BGR uint8、PyAV 视频帧和 ASD 的 RGBA、BGRA、RGB24、ARGB、ABGR、NV12、I420 帧 |
| `list_faces()` | 返回可见人脸的快照。每项有 id、原图像素坐标 box、last_seen 秒和 BGR 缩略图 thumbnail |
| `select_face(id)` | 只接受当前可见 ID，返回选择版本号。重复选择同一个 ID 不重置窗口 |
| `clear_selection()` | 取消选人，停止分离，清除旧任务和队列 |
| `append_audio(frame, create_time, sample_rate=16000)` | 接收小端单声道 PCM16 字节、int16 或浮点数组、ASD AudioFrame。二维数组按采样点 × 声道排列。浮点音频通常在 −1 到 1 之间 |
| `read_audio(timeout=None)` | 等待下一块，单位秒。0 表示不等待。超时或排空后返回 None。推理异常传回调用方 |
| `flush()` | 停止接受输入，补齐并处理尾段，等待排队推理完成。之后读到 None 为止 |
| `close()` | 释放跟踪器、缓存和线程。直接关闭会丢弃未读输出。建议使用 with 管理 |

同一会话支持一个视频生产者、一个音频生产者和一个输出消费者。建议每 20 ms 送一次音频，每秒采集 25 到 30 帧视频。输入采样率在同一会话中固定，支持 8 至 192 kHz。视频时刻必须递增。音频按采样数推进，容忍 5 ms 抖动，更大的正向缺口会重置上下文，明显重叠的包会报错。省略时间戳时，首包与视频使用单调时钟，随后音频包假定连续。

## 输出和延迟

`AudioChunk.pcm` 为 16 kHz 单声道 float32 数组。start_sample 从首个输入音频包的起点计数，首次选人前没有输出。正常块长为 8,000 点，尾段和补齐块可能更短。用于存档时按顺序写入所有块。用于监听时只播放当前 session_id 和 generation 对应的 ok 块，切换时清除外部缓存。已经送入硬件的声音无法撤回。

| status | 含义 |
| --- | --- |
| ok | 模型已分离该时段。此状态不表示本人正在说话 |
| lost | 目标跟踪丢失，输出静音 |
| unselected | 取消选人后的时间线，输出静音 |
| gap | 旧版本结果作废、音频中断或过载导致的缺口，按采样点数补静音 |

模型每次接收 2 秒混音和 50 张口型图。首窗左侧补 1.42 秒，收集 580 ms 有效数据后可调度推理。相邻预测在同一目标的 20 ms 重叠区淡化。500 ms 是正常输出步长，实际首块时间还包含跟踪、推理和设备缓冲。

目标超过 120 ms 没有有效口型时进入 lost。连续三帧重新匹配所选身份后恢复。人脸特征仅在本次会话内短期保留，超过 60 秒未见后过期，需重新选择。切换、取消、丢失和恢复都会使旧版本失效。这优先保证不播放上一人的声音，也会截去切换点附近仍在推理或排队的内容。需要完整原始时间线时使用[离线模式](offline.zh-CN.md)。

工作线程落后时，如果相邻两个半秒任务都尚未启动，则用较新的一次 2 秒推理同时提取两个半秒块。再持续过载时丢弃最旧任务，读取时以 gap 补静音。通过 `session.stats` 检查 pending、available、merged_windows、skipped_windows、dropped_chunks、stale_results、last_inference_ms 和 p95_ms。P95 统计最近至多 2,048 次模型调用，不含采集与播放。

## 复测

```sh
uv pip install pytest scipy
.venv/bin/python tests/fetch_meeting.py
sh tests/make_pair.sh
.venv/bin/python -m pytest -q
.venv/bin/python tests/replay.py --compare --output .validation/stream.wav
.venv/bin/python tests/replay.py --repeats 59
```

回放沿用[双人测试样例](offline.zh-CN.md)，按 25 fps 和 20 ms 音频包实时送入。先选左侧，第 4 至 6 秒左侧离场，回到画面后继续提取，第 8 秒切至右侧。单轮为 10.24 秒，59 轮为 604.16 秒。回放检查输出样本连续、离场静音、重获后有声及切换后 ID 正确。另用双人样例的两张人脸裁剪图在上下两条路径反向移动，验证横向换位、原位换人及超过 60 秒后重新分配 ID。设备模拟测试覆盖点击、切换、监听缓存、两段 WAV 和资源释放。

## 本机实测

Apple M5，CPU，ONNX Runtime，4 个推理线程。双人会议样例按真实时间回放 59 轮，每轮安排一次离场、重获及切换。摄像头和麦克风使用模拟设备验证程序逻辑，本次未开启真实设备。

| 指标 | 结果 |
| --- | ---: |
| 输入时长 / 含尾段排空的耗时 | 604.16 秒 / 605.39 秒 |
| 首包输入到首个有效块可读 | 0.981 秒 |
| 模型调用次数 / 推理 P95 | 883 次 / 475.1 ms |
| 已交付块对应的推理耗时中位数 | 366.5 ms |
| 合并窗口 / 过载跳窗 / 输出队列溢出 | 1 / 0 / 0 |
| 拦截的过期推理结果 / 返回给调用方的过期块 | 168 / 0 |
| 输出采样点 / 结束时待处理任务 | 9,666,560 / 0 |

本次达到推理 P95 低于 500 ms 的目标。首块耗时不含模型初始化与声卡播放。结果仅适用于这台机器、此次负载和测试样例，个别推理仍会超过 500 ms。

输出时间线上共有 353.24 秒模型结果、108 秒 lost 静音、142.92 秒 gap 静音。每轮只有 10.24 秒，反复切人、跟丢和重获使尚未交付的语音失效，平均每轮约 2.42 秒标为 gap。时间线连续不代表每句话都完整。59 轮的离场区间均全静音，重获和切换后均恢复有声。

另一次单轮回放的推理 P95 为 532.5 ms，超过步长。该轮首块 1.004 秒，从有效块首采样点到应用读出该块的延迟 P95 为 1.340 秒，包含收集窗口与尾段排空。运行时应关注队列和跳窗统计。

### 分离质量

单轮回放用 --compare 对照两条上游演示音轨，包含各段内的补静音。下表为波形相关系数，参考音轨本身也是分离结果，数值不能解读成准确率。

| 选择和区间 | 与左侧参考相关 | 与右侧参考相关 |
| --- | ---: | ---: |
| 左侧 0 至 4 秒 | 0.490 | 0.339 |
| 左侧重新出现 6.08 至 8 秒 | 0.044 | 0.578 |
| 切至右侧 8 至 10.24 秒 | 0.050 | 0.852 |

左侧重获后输出与右侧参考更接近，存在明显串音。人脸 ID 与任务版本检查只能拦截过期任务，无法排除 Falcon 在同一段混音中分离出其他人的声音。需要逐句核对时请保留原始材料。
