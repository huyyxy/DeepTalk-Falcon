# DeepTalk Falcon Web

[中文操作说明](../docs/web.zh-CN.md)

Open the local app in desktop Chrome. Camera capture, face matching and ONNX inference run in the browser. No upload endpoint or external model service is required.

## Run locally

With Python 3.10+, Node.js 22+ and npm, run these commands from this directory.

```sh
python3 ../tools/download_models.py
npm ci
npm run build
npm start
```

Open [the local app](http://127.0.0.1:8173/) and click **EN**. The single downloader verifies both ONNX models and the Pikachu face resource from DeepTalk-Falcon v0.0.1. The build checks all three files. The [native runtime](native/README.md) is already compiled.

- **Start live listening** requests camera and microphone access. Wear headphones, select them as your system output and turn down the volume before starting. Where supported, use the output menu below the video. Select a mirrored face box or card to hear the isolated voice automatically. Pause, switch faces or deselect to stop the old audio immediately. Resume starts from the current microphone input. A device change notification or output switch failure pauses playback. **End listening** releases the devices. Live sessions do not create recordings.
- Default monitoring warms up full and cached windows and adjusts its hop from 400 ms to 1.28 s based on inference time. When multiple faces are visible at selection or reacquisition, the minimum is 640 ms to limit bleed. Enable **Reduce two-speaker bleed** when listening if two people are consistently visible. This uses a second estimate to attenuate competing speech and can also reduce the desired voice. It adds latency and uses live hops of 720 ms to 1.36 s. The monitor reports inference time, estimated delay, skipped hops and rebuffer events.

Serve the contents of `dist` over localhost or HTTPS. Serve .wasm as application/wasm and .mjs as JavaScript. For multithreaded WASM use the two isolation headers in [serve.mjs](serve.mjs). The local server supports offline use after building. Camera mode prefers WebGPU for visual features and falls back to WASM if unavailable. The separator uses WASM. Use the offline Python API for video files.

## Tests

Run `npm test` for DSP and selection tests. With the local server running, Chrome installed and the two-person speech fixture prepared as in the [offline guide](../docs/offline.zh-CN.md), run `npm run test:browser`. FFmpeg prepares a simulated camera stream from the fixture. The browser test uses no physical devices. Outputs go to the project's .validation/web directory.


## Performance checks

With the local app running, use `node test/throughput.mjs` to compare cached and full visual encoding, and `node test/monitor.mjs` for simulated playback coverage. Set `DUAL=1` for the second-speaker mode. Run `node test/quality.mjs` for a fixed-window speech comparison using the pair fixture and both reference WAVs. See [measurements and limitations](../docs/web-performance.zh-CN.md).
