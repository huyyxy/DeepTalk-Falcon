# Python CLI 与 SDK 指南

本文档面向使用 Python 进行**视频离线人声导出**或**实时音视频流接入**的开发者。

---

## 1. 安装与准备

在仓库根目录下载模型并安装开发包（Python 3.10+）：

```sh
python3 tools/download_models.py
uv venv --python 3.11
uv pip install -e .
```

如需运行本地摄像头实时演示，额外安装 `realtime` 依赖（`sounddevice`）：

```sh
uv pip install -e '.[realtime]'
```

### 自定义模型目录

默认读取仓库根目录 `weights/`（需包含 `manifest.json`、两份 `.onnx` 和 `Pikachu`）。支持以下覆盖方式：

- 命令行：`--model-dir /path/to/weights`
- Python API：`FalconExtractorFactory(model_dir="/path/to/weights")`
- 环境变量：`DEEPTALK_FALCON_MODEL_DIR`（人脸资源也可单独用 `INSPIREFACE_RESOURCE_PATH` 指定）

---

## 2. 命令行工具

### 2.1 从视频导出指定人声（离线）

```sh
# 扫描人脸并交互式选人导出 WAV（16 kHz 单声道 PCM16，与原音轨等长）
.venv/bin/deeptalk-falcon meeting.mp4 --choose --out result
```

查看 `result/face_*.jpg` 确认编号，在终端输入 ID（如 `1`）即可生成 `result/speaker_1.wav`。

| 参数 | 说明 |
| --- | --- |
| 无选择参数 | 仅扫描并输出 `faces.json` 与人脸缩略图 |
| `--choose` | 扫描后在终端交互选人导出 |
| `--face-id 1 --face-id 2` | 导出指定的多个 ID |
| `--all` | 依次导出全部检测到的人物 |
| `--out DIR` | 输出目录（默认 `output/`） |
| `--overwrite` | 允许覆盖已有同名文件 |

> `--choose`、`--face-id`、`--all` 互斥；目标离场或漏检超过 120 ms 的区间自动补静音，保留原时间轴对齐。

### 2.2 本地摄像头实时演示

```sh
.venv/bin/deeptalk-falcon-live --monitor
```

- 戴上耳机后点击画面中的人脸框锁定目标（绿框），按 `C` 取消选择，按 `Q` / `Esc` 退出。
- `--record session-01`：按每次手动选人分别保存 WAV（如 `001_face_1.wav`）。
- `--camera 1` / `--mic 2`：指定设备编号（可用 `.venv/bin/python -m sounddevice` 查看音频设备）。

---

## 3. Python SDK

`FalconExtractorFactory().create()` 加载一次 ONNX 会话，可在多次 `open_file()` / `open_stream()` 间复用；每次打开会话都会创建独立的人脸跟踪器，**人脸 ID 仅在当前会话内有效**。

### 3.1 离线文件接口 `open_file()`

```python
from deeptalk_falcon import FalconExtractorFactory

extractor = FalconExtractorFactory().create()
with extractor.open_file("meeting.mp4") as video:
    faces = video.list_faces()  # id, intervals(秒), box(l,t,r,b), thumbnail(112x112 BGR)
    if faces:
        video.select_face(faces[0].id)
        result = video.export_wav("speaker_1.wav")
        print(result.duration_s, result.missing_intervals)
```

- `list_faces()` 与 `export_wav()` 均支持 `progress` 回调；回调返回 `False` 会中止任务并抛出 `InterruptedError`（不会残留半成品 WAV）。
- 支持可变帧率视频；音频临时缓存约 `230 MB/小时`，退出 `with` 时释放。

### 3.2 实时流接口 `open_stream()`

```python
from deeptalk_falcon import FalconExtractorFactory

extractor = FalconExtractorFactory().create()

def run_stream(events, target_id, on_chunk):
    with extractor.open_stream() as session:
        for kind, frame, ts in events:
            if kind == "video":
                faces = session.append_video(frame, create_time=ts)
                if session.stats["face_id"] is None and any(f.id == target_id for f in faces):
                    session.select_face(target_id)
            elif kind == "audio":
                session.append_audio(frame, create_time=ts, sample_rate=16000)

            while (chunk := session.read_audio(timeout=0)) is not None:
                on_chunk(chunk)

        session.flush()
        while (chunk := session.read_audio(timeout=0)) is not None:
            on_chunk(chunk)
```

| 方法 | 行为说明 |
| --- | --- |
| `open_stream(max_pending=2, max_output=32)` | 创建独立跟踪器、环形缓存与后台推理线程 |
| `append_video(frame, create_time)` | 同步跟踪并返回当前帧人脸；支持 OpenCV BGR、PyAV 帧及 RGBA/BGRA/RGB24/NV12/I420 |
| `append_audio(frame, create_time, sample_rate=16000)` | 接收单声道 PCM16 字节、`int16`/`float32` 数组；支持 8–192 kHz（会话内固定） |
| `list_faces()` | 返回当前可见人脸快照（`id`, `box`, `last_seen`, `thumbnail`） |
| `select_face(id)` / `clear_selection()` | 选中可见目标（返回 `generation` 版本号）或取消选中 |
| `read_audio(timeout=None)` | 读取下一个 `AudioChunk`（`timeout=0` 非阻塞，排空返回 `None`） |
| `flush()` / `close()` | `flush()` 排出尾段音频；`close()` 释放所有资源 |

### 3.3 `AudioChunk` 状态与播放约定

输出 `chunk.pcm` 为 `16 kHz` 单声道 `float32`（正常步长 500 ms = 8,000 样本，含 80 ms 右侧前瞻与 20 ms 交叉淡化）。

| `chunk.status` | 含义 | 处理建议 |
| --- | --- | --- |
| `ok` | 模型已分离该时段（不代表目标一定在说话） | 实时播放时核对 `session_id` 与 `generation` |
| `lost` | 目标超过 120 ms 未检测到有效口型（静音） | 连续 3 帧重新匹配后自动恢复 |
| `unselected` | 取消选人后的时间线（静音） | 归档时顺序写入，监听时跳过 |
| `gap` | 切人、音频中断或算力过载导致的缺口（补零） | 切换目标时应同步清空外部播放缓冲 |

> 可通过 `session.stats` 监控 `pending`、`merged_windows`、`skipped_windows`、`dropped_chunks`、`last_inference_ms`、`p95_ms`。

---

## 4. 测试与双人样例

```sh
# 单元测试
uv pip install pytest scipy
.venv/bin/python -m pytest -q

# 生成双人集成测试样例（.validation/pair.mkv，需要 FFmpeg 与 curl）
python3 tests/fetch_meeting.py
sh tests/make_pair.sh

# 实时流回放校验
.venv/bin/python tests/replay.py --compare --output .validation/stream.wav
```
