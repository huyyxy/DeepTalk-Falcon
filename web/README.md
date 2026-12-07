# DeepTalk-Falcon Web

[中文开发指南](../docs/web.zh-CN.md) · [Live demo](https://huyyxy.github.io/DeepTalk-Falcon/)

Select a face to hear that person's voice from the microphone mix. Capture, face tracking and inference run in the browser. Live sessions do not create recordings. Use the [Python API](../docs/offline.zh-CN.md) to process video files and export WAVs.

## Run locally

Install Python 3.10+, Node.js 22+ and npm. Run these commands from the `web/` directory.

```sh
python3 ../tools/download_models.py
npm ci
npm run build
npm start
```

Open [the local app](http://127.0.0.1:8173/) in desktop Chrome and click **EN**. Put on headphones and lower the volume before clicking **Start live listening**. Allow camera and microphone access, then select a face box or card. **Reduce two-speaker bleed** can help when two people stay in view. It adds latency and can attenuate the selected voice.

## Development

- Run `npm run build` after changing `src/`, then refresh the page. The server only serves `dist/`. The [native runtime](native/README.md) is precompiled.
- Run `npm test` for unit tests. For `npm run test:browser`, install Chrome and FFmpeg, prepare the [two-person fixture](../docs/offline.zh-CN.md#双人测试样例) and keep the server running. The test uses simulated devices and writes screenshots to `../.validation/web/`.
- Use `node test/throughput.mjs` for inference speed, `node test/monitor.mjs` for playback coverage and `node test/quality.mjs` for voice separation. See [measurements and limitations](../docs/web-performance.zh-CN.md).

## Deployment

Serve `dist/` over HTTPS or localhost. Serve `.wasm` as `application/wasm` and `.mjs` as JavaScript. For multithreaded WASM, copy the isolation headers from [serve.mjs](serve.mjs). Visual encoding prefers WebGPU and falls back to WASM. The separator runs on WASM.
