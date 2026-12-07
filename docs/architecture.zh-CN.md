# DeepTalk-Falcon 的 ONNX 技术方案

DeepTalk-Falcon 让用户从多人画面中选定一张脸，持续提取这个人的语音。Python 库返回人脸列表，调用方按 `face_id` 选人。Web 用户直接点击画面中的人脸框或人物卡。两种入口都支持切换和取消选择，输出可用于实时监听或保存为 WAV。

**Falcon 的视觉编码和语音分离统一使用 ONNX。模型构建、测试、安装和推理均不依赖 PyTorch。** Python 使用 ONNX Runtime，Web 优先在浏览器内使用 ONNX Runtime Web。多人跟踪沿用 DeepTalk-ASD 的 InspireFace，音频变换由普通信号处理代码完成。

其他人接话时，选中对象保持不变。两人同时说话时，Falcon 根据所选人的连续口型从混音中分离语音。只截取目标发言时间段会保留重叠人声，因此不能满足这一需求。

**实施进度**　Falcon Small 两张 ONNX 图已完成，CPU 与浏览器 WASM 已跑通。参见[转换与推理验证](onnx-validation.zh-CN.md)。[P1 文件接口与人脸选择](offline.zh-CN.md)已实现。[P2 实时流式提取与摄像头演示](streaming.zh-CN.md)已实现。[P3 浏览器选脸与实时监听](web.zh-CN.md)已实现。

## 使用体验

| 场景 | 选人方式 | 输出 |
| --- | --- | --- |
| Python 实时流 | 每次送入视频帧都返回当前人脸列表，也可以随时查询并选中一个 ID | 连续的单声道 PCM 块，附目标 ID、采样位置和状态 |
| Python 视频文件 | 先扫描全片，查看缩略图、ID、出现时间段，再选人 | 从片头开始提取，得到与原音轨等长的 WAV，可复用索引另选一人 |
| Web 摄像头 | 允许摄像头和麦克风访问，点击人脸框或人物卡 | 戴耳机，选脸即实时监听，可暂停或切人，不生成录音文件 |

例如，A 和 B 在同一画面，用户选 A。A 说话时保留 A，B 插话时继续提取 A，只有 B 说话时理想输出接近静音。A 离开画面且无法可靠跟踪时，该段输出静音并提示“等待 A 返回”。A 在画外继续说话的部分会丢失。模型在重叠发言、侧脸、遮挡或音画不同步时仍可能串音，界面用“已选中”表示锁定状态，输出电平单独显示。

## 系统分工

```text
视频 → 多人跟踪 → 人脸列表 → 选择 face_id → 连续的目标嘴部图
音频 → 单声道重采样 → 带采样时间的 16 kHz 混音
                         ↓
             按时间对齐音频和目标嘴部图
                         ↓
       口型编码 ONNX + 混音频谱 → 视听分离 ONNX
                         ↓
                 逆频谱变换还原波形
                         ↓
             拼接有效片段，缺失区间补静音
                         ↓
              PCM 流、实时监听或 WAV
```

**每个会话只有一处负责分配 ID。** Python 库由 Python 跟踪，纯浏览器模式由 Web Worker 跟踪。两端各自维护会话，使用相同的 ONNX 文件、预处理参数、窗口规则和测试样例。文件模式的画面标注、选人和提取必须共用同一份索引。

| 模块 | 复用基础 | DeepTalk-Falcon 需要补齐 |
| --- | --- | --- |
| 人脸检测与跟踪 | DeepTalk-ASD 的 InspireFace、五点定位、Web Worker 和人脸特征匹配 | 区分当前观测与历史记录，保证同帧一人一号，建立文件索引 |
| 目标管理 | DeepTalk-ASD 的人物卡和人脸框 | 手动选择、切换、丢失重获、旧结果作废 |
| 嘴部裁剪 | Falcon Studio 的嘴角中点、尺度标定和平滑方式 | Python 和 Web 使用等价的裁剪规则，同步采集时间 |
| 分离与拼接 | Falcon Small 的推理结构、Studio 的输出切片和 Space 的窗口算法 | 构建两张 ONNX 图，完成频谱变换、后处理与双端一致性验证 |
| 发布与演示 | DeepTalk-ASD 的工厂、模型缓存、CLI、中英文文档和 Demo | 独立安装包、文件导出、摄像头演示和静态 Web 页面 |

首版每个时间窗口只对选中人运行一次 Falcon，人数增加主要影响人脸跟踪。LR-ASD、Silero VAD、声纹识别均不作为必需依赖。若后续需要提示谁在说话，可额外显示 ASD 分数。不要用主讲人排名改写用户选择，也不要因其他人得分更高而切断选中人的声音。

## ONNX 模型与权重

执行 `python3 tools/download_models.py` 即可从 DeepTalk-Falcon 的固定快照下载两张 ONNX 图和 Pikachu。DeepTalk-ASD 仅作为设计和代码来源记录，安装、构建与运行均无需访问其仓库。

**第一项交付是可验证的 Falcon Small ONNX 模型包。** [官方权重目录](https://huggingface.co/JusperLee/Falcon/tree/main)列出的是 `falcon.pt` 和配置文件，本地 Falcon 仓库中也未找到可直接运行的 ONNX 图。现有权重只包含参数等信息，ONNX Runtime 不能直接加载。以下文件名与张量形状已通过推理验证。

### 两张固定形状的计算图

首版使用 FP32、批量 1、固定 2 秒窗口。已使用 ONNX opset 17 和 IR 9。避免依赖自定义算子。

| 模型 | 输入 | 输出 |
| --- | --- | --- |
| `falcon_visual.onnx` | 口型 `[1,1,50,88,88]` | 视觉特征 `[1,512,50]` |
| `falcon_separator.onnx` | 混音频谱 `[1,3,251,129]` 和视觉特征 `[1,512,50]` | 目标频谱的实部与虚部，实测为 `[1,2,252,129]` |

视觉图保留三维卷积前端和逐帧 ResNet。分离图从频谱编码卷积开始，包含音视频瓶颈、融合、时频分离、复数掩码和解码反卷积。按原始因果解码逻辑，时间轴左补 2 帧，反卷积后右裁 1 帧，所以输出比输入多一帧。保留原始补裁顺序，逆变换后按样本数截取。推理不需要训练期的对比损失和说话人投影头。

### 无 PyTorch 的模型构建

1. 优先核验与该版本 Falcon Small 对应的可信 ONNX 成品。如有可用成品，核对模型来源、输入输出、预处理及参考结果。缺少成品时，按下列步骤直接构建计算图。
2. 固定官方权重版本和 SHA-256。优先使用同版本的纯张量文件。只有 `.pt` 时，先检查容器格式。若为可识别的 ZIP 归档，在独立构建工具中按白名单解析张量元数据及存储块，检查类型、形状、偏移、步长、字节序和长度。拒绝未知对象和越界引用，禁止通用 pickle 反序列化。遇到不支持的格式则需要等价的安全张量文件，再继续映射。
3. 根据固定版本的配置和前向逻辑，用 NumPy 和 `onnx.helper` 构图，将 `video_model.*` 和 `audio_model.*` 对应的数值写入初始化器。逐项登记共享权重和仅训练时使用的参数。任何未解释的缺失、重复或尺寸不匹配都使构建失败。
4. 重点核对双向与单向 LSTM 的轴序及门顺序，将原权重的输入、遗忘、候选、输出门重排为 [ONNX LSTM](https://onnx.ai/onnx/operators/onnx__LSTM.html) 要求的输入、输出、遗忘、候选门。同步处理输入权重、递归权重、偏置和反向分支。另测 PReLU 广播、归一化、因果注意力掩码、最近邻缩放和复数掩码乘法。
5. 运行 ONNX 检查、形状推断、CPU 和浏览器加载测试。发布两张图及 `manifest.json`，记录来源版本、文件哈希、张量名与形状、归一化和频谱参数。部署端只接受校验通过的 ONNX 模型包，不读取训练检查点。

### 图外音频处理

Python 用 NumPy，浏览器用等价的 FFT 实现。每窗 32,000 个采样点，两端各反射填充 128 点，使用周期 Hann 窗、256 点 FFT、128 点帧移。单边频谱有 251 帧、129 个频点，依次堆叠实部、虚部和 `sqrt(real² + imag² + float32_eps)`。口型中心裁到 88×88，按 `(pixel / 255 - 0.421) / 0.165` 归一化。

分离后逐帧逆 FFT，加同一窗函数并重叠相加，除以对应的窗平方和。跳过左侧 128 点，取 32,000 点，再执行滑窗输出切片。合成随机输入的 NumPy 往返测试中，最大绝对误差约为 `1.79e-7`。额外追加第 252 帧不影响该截取范围。该测试只验证信号处理和长度，模型输出及分离质量需要单独验收。

## Python 库设计

包名为 `deeptalk-falcon`，导入名为 `deeptalk_falcon`。以下示例定义拟议接口。模型由工厂创建并复用，每个会话独立保存跟踪、音视频缓存和输出状态。

### 文件模式

```python
from deeptalk_falcon import FalconExtractorFactory

extractor = FalconExtractorFactory(model="small", provider="cpu").create()

with extractor.open_file("meeting.mp4") as video:
    faces = video.list_faces()
    for face in faces:
        print(face.id, face.intervals, face.thumbnail)

    if faces:
        target_id = int(input("选择人脸 ID > "))
        video.select_face(target_id)
        result = video.export_wav("target.wav")
        print(result.duration_s, result.missing_intervals)
```

第一次调用 `list_faces()` 触发索引，可订阅进度、取消。索引按媒体时间戳记录轨迹片段、框、关键点、质量和代表缩略图。全片关联仅合并高置信且没有时间冲突的轨迹。存在疑问时保留多个 ID，允许在导出前预览各片段。第二遍解码只裁选中人的嘴部，逐窗推理并写入 WAV。更换目标复用同一索引，避免重新检测后 ID 变化。

长视频只保留有限的音视频窗口，轨迹元数据可分块写入任务临时目录。索引绑定源文件指纹、方向、时间基和检测配置。文件变化则拒绝旧索引。无音轨、无人脸、ID 无效、全程没有有效口型分别给出明确错误或空列表，避免生成看似成功的空文件。

### 实时模式

| 实时接口 | 行为 |
| --- | --- |
| `session = extractor.open_stream()` | 新建会话，初始未选人 |
| `session.append_video(frame, create_time=t)` | 接收视频帧及其采集时刻，返回本帧可见的 `list[LiveFace]` |
| `session.list_faces()` | 返回当前可见列表快照，含 `id`、`box`、`last_seen` 和缩略图 |
| `session.select_face(face_id)` | 校验 ID，切换目标并返回选择版本号。重复选择同一目标不打断输出 |
| `session.append_audio(frame, create_time=t_end)` | 沿用 ASD 的音频块结束时刻约定，音频与视频使用同一单调时钟 |
| `session.read_audio(timeout=...)` | 从队列取出 `AudioChunk`，包含 `pcm`、`sample_rate`、`start_sample`、`face_id`、`generation`、`status` |
| `session.clear_selection()` | 取消选人，停止提取并清空待播放结果 |
| `session.flush()` 和 `session.close()` | 前者排出有效尾段，后者释放设备、线程、缓存和特征 |

视频输入同步跟踪人脸，Falcon 推理在独立工作线程执行。内部输出为 16 kHz 单声道 float32，WAV 默认写 PCM16。实时未选择时不运行 Falcon。已开始的时间线遇到丢失、取消或跳窗，以明确标记的静音补齐。模型加载失败和推理异常单独报错，始终禁止把原混音当作分离结果返回。

## 身份与切换规则

对外的 `face_id` 只在本次会话或文件索引内有效。跟踪器的 `track_id` 可能在遮挡后改变。实时用短期人脸特征历史辅助找回目标，同一帧已分配的 ID 不得再次分配。历史保留时长先沿用 ASD Web 的 60 秒，再按实测调整。文件使用整段索引，避免因一次长时间切镜就永久丢掉同一人的早期片段。

| 事件 | 处理规则 |
| --- | --- |
| 未选择或取消选择 | 继续显示人脸，停止目标监听，不自动选最大脸 |
| 选中 A | 高亮 A，建立新的输出时间起点，收集 A 的口型和同步音频 |
| 其他人讲话 | 继续锁定 A，模型根据 A 的口型分离 |
| A 被遮挡或跟丢 | 保留选中 ID。只在同一条可靠轨迹上容忍短时采集抖动。身份不确定即静音，不沿用原位置的新面孔 |
| A 重新出现 | 特征唯一匹配且连续多帧确认后，重建上下文。匹配有歧义或历史过期则提示重选 |
| 从 A 切到 B | 立即停止 A 的排队播放，清空口型、音频历史和拼接缓存。从切换点开始为 B 建新窗口 |

每次切换、取消、跟丢或重新锁定都更新 `generation`。推理请求、应答和播放器携带 `session_id + generation + face_id + start_sample`。播放器丢弃过期结果，并停止已经排入 Web Audio 的旧音源。即使快速执行 A → B → A，也不会把第一次 A 的迟到结果当成新音频。Web 摄像头只做实时监听，文件导出一次固定一个 ID。

## 口型与时间对齐

### 口型裁剪

ASD 使用 112×112 嘴部图，Falcon 运行时要求 96×96 灰度图。优先从原始帧重新裁剪。用两嘴角中点定位，初始方框边长参考 Studio 的约 2.13 倍嘴宽，随后按脸宽变化平滑调整。只在同一连续轨迹内平滑。嘴部关键点无效时标为缺失。

Python 已能读取双嘴角。ASD 的 Web 原生桥只导出嘴部中点，还会在定位失败时提供估算位置。Falcon 已扩展桥和 Worker，重建 WASM，返回双嘴角并标记无效结果。用相同视频对比 InspireFace 五点裁剪和 Studio 的 MediaPipe 裁剪。如果五点方案对侧脸或小脸的分离质量明显下降，在选中脸区域增加精细口型定位，身份仍由原跟踪器维护。

### 滑窗推理

| 项目 | 首版参数 |
| --- | --- |
| 混合音频 | 16 kHz 单声道 float32，每窗 32,000 个样本，不做逐窗峰值归一化 |
| 目标口型 | 25 fps，每窗 50 张 96×96 的 uint8 灰度图。运行时中心裁到 88×88，再按训练参数归一化 |
| 输出节奏 | 2 秒窗口，每次输出 8,000 个新样本，即 500 ms |
| 边界处理 | 预留右侧 80 ms，连续同目标的相邻预测做 20 ms 交叉淡化 |
| 起点和终点 | 左侧补 1.42 秒静音并复制新目标首张有效口型，尾部补齐后裁到真实样本数 |

音频采样序号是统一时间轴。文件按音视频各自的 PTS 和起始偏移对齐，保留原音轨长度。每个视频槽位间隔 640 个采样点，按槽位中心寻找同一目标最近的有效帧。**500 ms 对应 12.5 帧**，每步固定取 12 或 13 帧都会积累误差。超出容差的缺口切断连续段，不能跨人、跨镜头补帧。边界补帧仅用于有效段首尾，缺失段在输出时间线上置零。

Python 实时模式在模型预热后，首个完整输出块最早需要收集约 **580 ms** 数据，还要加上计算、传输和播放缓冲。80 ms 仅为右侧上下文。实时每 500 ms 都要处理一个窗口。若持续跟不上，限制队列长度并报告跳窗，重置拼接状态。离线按顺序处理全部窗口，不跳过有效音频。

## Web 方案

浏览器摄像头模式已采用设备预热、自适应步长和视觉特征缓存。普通监听每块 400 ms 至 1.28 秒（选人时多人同框至少 640 ms），双人串音抑制每块 720 ms 至 1.36 秒。具体取舍与验证见[Web 性能与串音对照](web-performance.zh-CN.md)。

沿用 DeepTalk-ASD 的视频区、框、人物卡和中英文切换。Falcon 已为人脸框启用点击，人脸框与卡片共用同一选择动作，选中项显示“已锁定 #ID”，保留取消按钮。摄像头预览按镜像映射坐标，文件预览按实际显示区域处理旋转和黑边。框重叠时可用带缩略图的卡片精确选择。目标离开时固定保留选中卡，显示等待状态。

**Web 默认按纯静态页面设计。** 复用 ASD 的摄像头、AudioWorklet、InspireFace Worker 和人物卡。独立推理 Worker 通过 [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) 加载两张图。摄像头视觉图优先使用 WebGPU，可回退到 WASM。音频图使用 WASM。主线程只负责选择、显示和播放。摄像头画面和麦克风音频留在浏览器，静态服务器只分发页面、运行库和模型。

若本机浏览器持续无法跟上当前输出步长，明确显示设备性能限制，继续支持离线处理。可选提供本机 ONNX Runtime 服务加速实时模式，用户主动启用后才向回环地址发送混音和选中人的嘴部图。该模式仍由浏览器分配 ID，服务仅负责推理。

## 工程组织和运行环境

```text
DeepTalk-Falcon/
  src/deeptalk_falcon/
    offline.py          # 工厂、提取器、人脸索引和文件导出
    stream.py           # 实时 API、目标状态和结果队列
    live.py             # 本地摄像头、监听和分段录音
    face.py             # 检测、身份关联、口型裁剪
    media.py            # 解码、采样时钟、窗口与音频拼接
    runtime.py          # ONNX Runtime、频谱变换及口型归一化
    __main__.py         # 离线命令行
  tools/onnx/           # 独立建图、参数映射和验证工具
  web/                  # 浏览器端采集、框选、监听和下载
  tests/                # 时间轴、身份、切换、模型对照和浏览器测试
  weights/              # 权重清单与下载校验
  docs/
```

- Python 默认用 ONNX Runtime CPU。CUDA 和 CoreML 作为可选加速路径，逐个验证算子覆盖和性能。显式指定的执行提供程序不可用时给出错误，显示实际执行方式。标准安装不包含建图工具。
- 在干净环境中验证 Python 3.11、NumPy、OpenCV、InspireFace 和 ONNX Runtime。仅参考 Falcon Studio 的模型逻辑和配置，不安装上游训练或演示环境。持续集成检查直接和间接依赖，并在未安装 `torch` 的环境运行构建与端到端测试。
- 支持本地模型路径、按清单预下载、哈希校验、缓存与离线模式。提供 `download-models`、`info`、`web` 和文件扫描、按索引提取命令。模型会话预热后复用。发布前分别核对代码、模型权重及浏览器资源的再分发条件。

## 实施顺序与验收

| 阶段 | 交付 | 通过条件 |
| --- | --- | --- |
| 0 获得 ONNX 模型 | 两张 FP32 图、权重映射清单、测试向量 | ONNX 检查通过。Python CPU 和浏览器 WASM 可执行，输出有限、形状正确。全程不安装 torch |
| 1 验证推理和口型 | 同一双人片段分别提取 A 和 B | 对照可获得的上游参考向量，比较两端各阶段输出，并完成五点与 Studio 裁剪对照。缺少上游参考时标注等价性未验证 |
| 2 完成文件版 | Python 人脸列表、全片索引、按 ID 输出 WAV 和 CLI | 同一索引能分别导出两人。片头片尾、非整秒、可变帧率和晚出场均对齐，输出样本数等于重采样后原音轨 |
| 3 完成实时库 | 摄像头 Demo、送帧、读 PCM、切换与重获 | 交叉走位、离场、同位置换人、快速切换、迟到结果测试通过。统计首块耗时、持续吞吐与丢窗率 |
| 4 完成 Web 和发布 | 摄像头点选与实时监听，安装包与中英文说明 | 框与卡片选择一致，镜像点选准确，切换后旧音频不再播放。干净环境可安装，预下载后可断网运行 |

用两路有独立干净参考的授权讲话素材构造测试。分别覆盖 A 单说、B 单说、同时发言和双方静音。对重叠段比较提取前后的 SI-SDR 改善量，对仅干扰者讲话的区间测残留能量，对目标单说区间检查目标失真和吞字。另用实际摄像头验证遮挡、头部转动和走位。用已有可信参考输出或独立的干净语音建立质量基线。Python 与浏览器结果一致只能证明两端实现一致，不能单独证明模型正确。

实时性能按设备单独报告。建议连续运行 10 分钟，以每步处理耗时 P95 低于 500 ms、队列不持续增长作为初步目标，同时报告端到端延迟和跳窗率。身份切换测试要求旧版本结果进入新播放队列的次数为零。这个指标只衡量程序切换正确性，模型本身的串音另行评估。

## 源码基线

以下文件只用于核对模型结构、预处理及窗口算法。构建和运行均不导入 Falcon Studio。

| 本地版本 | 重点入口 |
| --- | --- |
| DeepTalk-ASD `363ba3b` | `src/deeptalk_asd/asd.py`、`src/deeptalk_asd/face_detector/inspireface_detector.py`、`src/deeptalk_asd/audio_timing.py` |
| DeepTalk-ASD Web `363ba3b` | `web/src/app.js`、`web/src/identity.js`、`web/native/bridge.cpp`、`web/src/inspire-worker.js` |
| Falcon `a591f63` | `studio/falcon_runtime.py`、`studio/falcon_model/PROVENANCE.md`、`studio/web/mouth-tracker.js` |
| Falcon Small 结构 `a591f63` | `studio/configs/Falcon.yml`、`studio/falcon_model/models/Falcon.py`、`studio/falcon_model/models/Falcon_Contrastive.py`、`studio/falcon_model/videomodels/frcnn_videomodel.py` |
| Falcon 窗口和输出 `a591f63` | `studio/server.py` 的 `OutputSlicer`、`studio/web/app.js` 的 `maybeInfer`、`space/clip.py` 的窗口与拼接函数 |
