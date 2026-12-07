# 按人脸 ID 提取视频中的语音

在同一文件会话中扫描一次人脸，按缩略图选择目标，再导出等长的 16 kHz 单声道 PCM16 WAV。选中人离开画面后，对应时间段保留静音。第一版支持 Falcon Small、CPU 和单次单目标导出。

## 快速开始

当前工作区已经装好项目虚拟环境和模型。从项目根目录运行以下命令，把输入路径换成自己的视频。输出目录建议每次使用新名称。

```sh
.venv/bin/deeptalk-falcon meeting.mp4 --choose --out result
```

扫描完成后查看输出目录中的 face_1.jpg 等缩略图，回到终端输入人脸 ID，按回车。输入 1 会生成 speaker_1.wav。直接按回车只保存人脸索引和缩略图。

| 参数 | 用途 |
| --- | --- |
| 不传选择参数 | 只写入 faces.json 和缩略图 |
| --choose | 预览缩略图后在同一会话输入 ID |
| --face-id 1 --face-id 2 | 在本次索引中依次提取两个 ID |
| --all | 逐个导出所有检测到的人物 |
| --overwrite | 允许替换同名结果。默认保护已有文件 |

在新环境中建议使用 Python 3.11。以下命令以项目根目录作为工作目录，按仓库清单下载并验证两张 ONNX 图。

```sh
uv venv --python 3.11
uv pip install -e .
.venv/bin/python tools/download_models.py
.venv/bin/python tools/download_face.py
```

如要使用其他模型目录，可传 model_dir 或设置 DEEPTALK_FALCON_MODEL_DIR。目录下需有 manifest.json、两张 ONNX 图和 Pikachu 资源包。人脸模型也可通过 INSPIREFACE_RESOURCE_PATH 单独指定。安装包外的模型需自行准备。人脸模型的使用及分发条件应单独核对。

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

- face.thumbnail 是 112×112 的 BGR 数组。box 为首次出现时旋转校正后的像素坐标，依次为左、上、右、下。intervals 以音轨起点为零，单位为秒，区间右端不包含在内。
- 在同一会话中可再次调用 select_face 和 export_wav，也可用 clear_selection 取消选择。ID 的有效范围是本次扫描，跨文件或重新扫描后需重新核对。faces.json 用于查看，尚不支持跨进程载入。
- list_faces 和 export_wav 接受 progress 回调。回调接收时间轴进度，返回 False 可中止处理并抛出 InterruptedError。取消导出时不会留下半成品 WAV。
- 默认使用第一条音轨和视频轨。按时间戳对齐，支持可变帧率。音频临时缓存约占每小时 230 MB，关闭会话时释放。人脸轨迹元数据随帧数增加。单个 WAV 受 4 GiB 容量限制。

## 验证记录

双人测试将 Falcon 公开的小型、中型会议样例画面并排，混合两条演示目标语音，并在第 4 到 6 秒移除左侧画面和对应语音。输入长 10.24 秒，两个目标各生成 163,840 个采样点。左侧人物返回后恢复原 ID，离场区间的 32,000 个样本全部为零。右侧音轨在这段时间保持有声。

| 导出音轨 | 与目标参考的波形相关系数 | 与另一人的波形相关系数 |
| --- | ---: | ---: |
| 左侧 | 0.592 | 0.255 |
| 右侧 | 0.994 | 0.031 |

左侧结果仍有可测的另一人语音残留。参考音轨来自上游分离结果，相关系数不能作为分离准确率。另用 44.1 kHz 双声道 AAC 和可变帧率 MP4 验证非整秒导出，音轨时长 2.370998 秒，WAV 长 2.371 秒。

如需复测，安装 FFmpeg 后从项目根目录运行以下命令。真实双人测试依赖两段公开会议样例，未准备样例时该测试会跳过。

```sh
uv pip install pytest scipy
.venv/bin/python tests/fetch_meeting.py
sh tests/make_pair.sh
.venv/bin/python -m pytest -q
.venv/bin/python tests/verify.py
```

摄像头和按帧输入见[实时流式提取](streaming.zh-CN.md)。短暂漏检在同一轨迹内最多容忍 120 ms。身份匹配存在误差，严重遮挡或侧脸可能导致同一人分成多个 ID。无法依靠画面提取长期离开镜头的讲话。
