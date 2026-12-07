# DeepTalk Falcon

从多人画面中选中一张脸，实时监听这个人的声音，或从视频文件中提取目标语音并导出 WAV。Web 端在浏览器本地完成处理，Python 接口支持按人脸 ID 选择目标。推理使用 ONNX Runtime，无需 PyTorch。

## 启动 Web

准备 Python 3、Node.js 22 或更高版本和 npm。在仓库根目录运行以下命令。

```sh
python3 tools/download_face.py
cd web
npm ci
npm run build
npm start
```

用桌面版 Chrome 打开 [本地页面](http://127.0.0.1:8173/)。先戴好耳机并确认音频输出，再点击「开启实时监听」。允许摄像头和麦克风权限后，点击人脸即可收听。摄像头模式不生成录音文件。

仓库包含转换后的两份 Falcon Small ONNX 模型和浏览器人脸检测运行库。首次构建前，上述脚本会下载并校验人脸模型资源。模型来源和许可见[转换说明](docs/onnx-validation.zh-CN.md)及[第三方声明](web/notices/SOURCES.txt)。

## 文档

- [Web 使用指南](docs/web.zh-CN.md) · [English Web guide](web/README.md)
- [Python 文件处理](docs/offline.zh-CN.md) · [实时流式提取](docs/streaming.zh-CN.md)
- [整体方案](docs/architecture.zh-CN.md) · [监听延迟和串音验证](docs/web-performance.zh-CN.md)
