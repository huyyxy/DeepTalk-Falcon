# 从视频按人脸 ID 导出 WAV

按 [README](../README.md#准备模型) 下载模型并安装 Python 包。下列命令从仓库根目录运行，输入视频须包含音轨和画面。

## 命令行

```sh
.venv/bin/deeptalk-falcon meeting.mp4 --choose --out result
```

查看 `result/face_*.jpg`，在终端输入 ID。输入 `1` 会生成 `result/speaker_1.wav`，直接回车只保留索引和缩略图。输出为 16 kHz 单声道 PCM16 WAV，与原音轨等长。

| 参数 | 用途 |
| --- | --- |
| 不传选择参数 | 只写入 `faces.json` 和缩略图 |
| `--choose` | 在本次扫描后交互选人 |
| `--face-id 1 --face-id 2` | 在本次索引中依次导出两个 ID |
| `--all` | 逐个导出所有检测到的人物 |
| `--out DIR` | 输出目录，默认为 `output/` |
| `--overwrite` | 允许替换同名文件，默认遇到同名文件会报错 |

`--choose`、`--face-id` 和 `--all` 互斥。ID 只在本次扫描内有效，`faces.json` 仅供查看。遮挡或侧脸可能使同一人被分成多个 ID。同一轨迹最多容忍 120 ms 的漏检，长时间离场的部分会静音。

## 模型路径

默认读取仓库的 `weights/`。可通过命令行 `--model-dir`、工厂参数 `model_dir` 或环境变量 `DEEPTALK_FALCON_MODEL_DIR` 指定含 `manifest.json`、两份 ONNX 模型和 `Pikachu` 的目录。人脸资源也可用 `INSPIREFACE_RESOURCE_PATH` 单独指定。

## Python 用法

```python
from deeptalk_falcon import FalconExtractorFactory

extractor = FalconExtractorFactory().create()
with extractor.open_file("meeting.mp4") as video:
    faces = video.list_faces()
    for face in faces:
        print(face.id, face.intervals, face.box)
    if faces:
        target = int(input("选择人脸 ID > "))
        video.select_face(target)
        result = video.export_wav(f"speaker_{target}.wav")
        print(result.duration_s, result.missing_intervals)
```

- `face.thumbnail` 是 112×112 的 BGR 数组。`box` 为首次出现时旋转校正后的像素坐标，依次为左、上、右、下。`intervals` 以音轨起点为零，单位为秒，区间右端不包含在内。
- 在同一会话中可再次调用 `select_face` 和 `export_wav`，也可用 `clear_selection` 取消选择。
- `list_faces` 和 `export_wav` 接受 `progress` 回调。回调接收时间轴进度，返回 `False` 可中止处理并抛出 `InterruptedError`。取消导出时不会留下半成品 WAV。
- 默认使用第一条音轨和视频轨。按时间戳对齐，支持可变帧率。音频临时缓存约占每小时 230 MB，关闭会话时释放。人脸轨迹元数据随帧数增加。单个 WAV 受 4 GiB 容量限制。

## 双人测试样例

Python 集成测试、实时回放和 Web 端到端测试共用 `.validation/pair.mkv`。准备好 FFmpeg 和 curl 后，从仓库根目录执行一次。脚本下载上游会议样例并合成 10.24 秒的双人视频。

```sh
python3 tests/fetch_meeting.py
sh tests/make_pair.sh
```

运行 Python 集成测试需安装 `pytest` 和 `scipy`，命令见[开发与测试](../README.md#开发与测试)。

## 验证记录

双人测试将 Falcon 公开的小型、中型会议样例画面并排，混合两条演示目标语音，并在第 4 到 6 秒移除左侧画面和对应语音。输入长 10.24 秒，两个目标各生成 163,840 个采样点。左侧人物返回后恢复原 ID，离场区间的 32,000 个样本全部为零。右侧音轨在这段时间保持有声。

| 导出音轨 | 与目标参考的波形相关系数 | 与另一人的波形相关系数 |
| --- | ---: | ---: |
| 左侧 | 0.592 | 0.255 |
| 右侧 | 0.994 | 0.031 |

左侧结果仍有可测的另一人语音残留。参考音轨来自上游分离结果，相关系数不能作为分离准确率。另用 44.1 kHz 双声道 AAC 和可变帧率 MP4 验证非整秒导出，音轨时长 2.370998 秒，WAV 长 2.371 秒。
