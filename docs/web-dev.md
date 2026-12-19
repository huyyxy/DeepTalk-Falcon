# Web 开发、测试与部署

[在线演示](https://huyyxy.github.io/DeepTalk-Falcon/) · [English Web guide](../web/README.md) · [系统架构](architecture.md)

Web 端完全在浏览器本地完成采集、人脸跟踪与 ONNX 推理（支持 WebGPU 加速视觉编码 + 多线程 WASM 语音分离），不上传音视频，也不保存录音。

---

## 1. 本地开发

需要 Python 3.10+（仅用于下载模型）与 Node.js 22+。以下命令均在仓库根目录执行：

```sh
python3 tools/download_models.py
npm --prefix web ci
npm --prefix web run build
npm --prefix web start
```

在桌面版 Chrome 打开 `http://127.0.0.1:8173/`：

1. 戴好耳机并调低音量，点击 **开启实时聚焦**（英文版 **Start listening**）；
2. 页面中央会展示三份本地模型的下载与初始化进度；
3. 开启摄像头后，点击画面中的人脸框或右侧人物卡片即可在耳机中只听清 TA 的声音；
4. 顶栏支持一键切换 **镜像 / Mirror**，底部展示近 10 秒的 **麦克风收音** 与 **耳机人声** 双路柱状声纹图；两人同框串音明显时可勾选 **减少旁边人声干扰**（会略微增加延迟）。

> `npm --prefix web start` 仅托管 `web/dist/`。修改 `web/src/` 后需重新执行 `npm --prefix web run build` 并刷新页面；端口冲突时可用 `PORT=8174 npm --prefix web start`。

---

## 2. 构建产物说明

[`web/build.mjs`](../web/build.mjs) 会执行以下步骤并输出到 `web/dist/`：

- 按 `weights/manifest.json` 校验 `falcon_visual.onnx`、`falcon_separator.onnx` 与 `Pikachu` 的 SHA-256；
- 通过 [`web/visual.mjs`](../web/visual.mjs) 将浏览器版 `falcon_visual.onnx` 改写为动态帧数 5 通道 2D 卷积，以支持相邻窗口的特征复用；
- 复制预编译的 [InspireFace WASM 运行时](../web/native/README.md)、ONNX Runtime Web 依赖、第三方声明与前端静态文件，并用 `esbuild` 打包 `app.js`、`face.js`、`infer.js`。

---

## 3. 测试

```sh
# 1) 核心 DSP / 调度 / 缓存单元测试（无需启动服务）
npm --prefix web test

# 2) 浏览器端到端测试（需桌面版 Chrome、FFmpeg、双人样例 .validation/pair.mkv，且本地服务已启动）
npm --prefix web run test:browser
```

- 端到端测试使用模拟摄像头与音频流，拦截外部网络请求，截图输出到 `.validation/web/`；如更改本地端口，传入 `FALCON_URL=http://127.0.0.1:8174/`。
- 性能与串音专项脚本位于 `web/test/`（`throughput.mjs`、`monitor.mjs`、`quality.mjs`）。

---

## 4. 部署与发布

### 4.1 静态站点部署要求

将 `web/dist/` 部署到任意 HTTPS 静态托管服务即可，注意两项配置：

- **MIME 类型**：`.wasm` 返回 `application/wasm`，`.mjs` 返回 `text/javascript`。
- **跨源隔离（多线程 WASM）**：返回以下响应头（参考 [`web/serve.mjs`](../web/serve.mjs)）；若托管平台不支持自定义响应头（如 GitHub Pages），[`web/src/start.js`](../web/src/start.js) 会自动注册 Service Worker（`isolation.js`）补齐隔离头：
  ```http
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  ```

### 4.2 GitHub Pages 发布流程

[`.github/workflows/pages.yml`](../.github/workflows/pages.yml) 在推送 `v*` 标签时自动执行 `npm ci` → `npm test` → 下载模型 → `npm run build` → 部署到 GitHub Pages（受仓库 `github-pages` 环境保护规则限制，仅 `v*` 标签允许触发部署）：

```sh
git tag -a v0.0.10 -m "Release note"
git push origin v0.0.10
```
