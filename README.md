# DeepTalk Falcon

从多人画面中选中一张脸，实时监听这个人的声音，或从视频文件中提取目标语音并导出 WAV。Web 端在浏览器本地完成处理，Python 接口支持按人脸 ID 选择目标。推理使用 ONNX Runtime，无需 PyTorch。

## 在线演示

[打开 DeepTalk Falcon Web](https://huyyxy.github.io/DeepTalk-Falcon/)。推荐使用桌面 Chrome。首次使用需下载模型和运行库，请戴好耳机再开启监听。音视频在浏览器本地处理。

## 启动 Web

准备 Python 3.10 或更高版本、Node.js 22 或更高版本和 npm。在仓库根目录运行以下命令。

```sh
python3 tools/download_models.py
python3 tools/download_face.py
cd web
npm ci
npm run build
npm start
```

用桌面版 Chrome 打开 [本地页面](http://127.0.0.1:8173/)。先戴好耳机并确认音频输出，再点击「开启实时监听」。允许摄像头和麦克风权限后，点击人脸即可收听。摄像头模式不生成录音文件。

下载脚本从 [Hugging Face v0.0.1](https://huggingface.co/huyyxy/DeepTalk-Falcon/tree/main/v0.0.1) 获取两份 ONNX 模型，按清单校验 SHA-256 后保存到 `weights/`。已通过校验的模型会直接复用。人脸资源由第二个脚本下载。模型来源和许可见[转换说明](docs/onnx-validation.zh-CN.md)及[第三方声明](web/notices/SOURCES.txt)。

## 文档

- [Web 使用指南](docs/web.zh-CN.md) · [English Web guide](web/README.md)
- [Python 文件处理](docs/offline.zh-CN.md) · [实时流式提取](docs/streaming.zh-CN.md)
- [整体方案](docs/architecture.zh-CN.md) · [监听延迟和串音验证](docs/web-performance.zh-CN.md)

## 发布演示

仅推送名称以 `v` 开头的 Git 标签（如 `v0.0.1`）时，GitHub Actions 才会运行测试、下载固定版本的模型、构建 Web 并发布到 GitHub Pages。普通分支推送不会部署。后续版本请在目标提交上创建新标签并推送该标签。Web 版本与模型版本独立，升级模型时需同步更新下载脚本和校验清单。
