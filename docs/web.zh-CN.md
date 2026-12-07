# Web 开发与部署

[本地启动](../README.md#web) · [English guide](../web/README.md) · [源码入口](architecture.zh-CN.md)

## 开发循环

首次运行先按 README [下载模型](../README.md#准备模型)并安装 Web 依赖。以下命令均从仓库根目录运行。

```sh
npm --prefix web run build
npm --prefix web start
```

`start` 只提供 `web/dist/` 下的静态文件。修改源码后，在另一个终端重新运行构建命令，刷新[本地页面](http://127.0.0.1:8173/)即可。默认端口被占用时可用 `PORT=8174 npm --prefix web start`。

[构建脚本](../web/build.mjs)校验两份 ONNX 模型和 Pikachu，将改写后的视觉图、运行库和第三方声明写入 `web/dist/`。仓库已包含编译好的 [InspireFace WASM](../web/native/README.md)。构建后可以断网使用，音视频和人脸特征留在浏览器内。

## 手动检查

1. 戴好耳机并调低音量。点击「开启实时监听」，允许摄像头和麦克风权限。选人前应保持静音。
2. 点击镜像画面中的人脸框或人物卡，确认开始播放。切换目标时，旧目标的待播音频应立即停止。
3. 暂停后再继续，应从当前输入恢复。设备变化或切换输出失败时，确认耳机输出后再继续。
4. 「取消选择」保留采集，「结束监听」释放设备和 Worker。页面不保存录音。

两人持续同框且串音明显时，可试用「双人串音抑制」。第二次分离会增加延迟，也可能削弱目标语音。排查断续时先关闭该选项，观察推理耗时、跳窗和补缓冲次数。计算方式和实测数据见[延迟与串音测量](web-performance.zh-CN.md)。

## 自动化测试

`npm --prefix web test` 运行单元测试，无需启动服务。端到端测试需要桌面版 Chrome、FFmpeg 和[双人样例](offline.zh-CN.md#双人测试样例)。保持本地服务运行，在另一终端运行以下命令。

```sh
npm --prefix web run test:browser
```

测试使用模拟音视频流，拦截外部请求，截图写入 `.validation/web/`。使用其他端口时，设置 `FALCON_URL=http://127.0.0.1:8174/`。

## 部署

将 `web/dist/` 的内容部署到 HTTPS 站点。为 `.wasm` 返回 `application/wasm`，为 `.mjs` 返回 JavaScript 类型。多线程 WASM 需要跨源隔离，响应头见[本地服务器](../web/serve.mjs)。视觉编码优先使用 WebGPU，不可用时回退到 WASM。语音分离使用 WASM。

[GitHub Pages 工作流](../.github/workflows/pages.yml)只在推送 `v*` 标签时运行 Web 单元测试、下载模型、构建并部署。普通分支推送不会发布。模型版本独立于 Web 标签，升级时同步更新[下载脚本](../tools/download_models.py)和[校验清单](../weights/manifest.json)，并核对[第三方资源](../web/notices/SOURCES.txt)的分发条件。
