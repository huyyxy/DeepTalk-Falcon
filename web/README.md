# DeepTalk Falcon Web

[中文操作说明](../docs/web.zh-CN.md)

Open the local app in desktop Chrome. File selection, camera capture, face matching, ONNX inference and WAV generation run in the browser. No upload endpoint or external model service is required.

## Run locally

With Node.js 22 or later, npm and the project weights in place, run these commands in this directory.

```sh
npm ci
npm run build
npm start
```

Open [the local app](http://127.0.0.1:8173/) and click **EN**. For a fresh checkout, prepare the [Falcon ONNX graphs](../docs/onnx-validation.zh-CN.md) and run `python3 tools/download_face.py` from the project root first. The build checks the weights. The [native runtime](native/README.md) is already compiled.

- **Open video** accepts supported local video codecs. Wait for the full scan, select a face box or person card, and drag the playhead to preview up to five seconds. Choose **Extract voice** for the entire audio track. Change the selection to export another person without rescanning.
- **Start live listening** requests camera and microphone access. Wear headphones, select them as your system output and turn down the volume before starting. Where supported, use the output menu below the video. Select a mirrored face box or card to hear the isolated voice automatically. Pause, switch faces or deselect to stop the old audio immediately. Resume starts from the current microphone input. A device change notification or output switch failure pauses playback. **End listening** releases the devices. Live sessions do not create recordings.
- Default monitoring warms up full and cached windows and adjusts its hop from 400 ms to 1.28 s based on inference time. When multiple faces are visible at selection or reacquisition, the minimum is 640 ms to limit bleed. Enable **Reduce two-speaker bleed** when listening or extracting a file if two people are consistently visible. This uses a second estimate to attenuate competing speech and can also reduce the desired voice. It adds latency and uses live hops of 720 ms to 1.36 s. The monitor reports inference time, estimated delay, skipped hops and rebuffer events.
- Save file results before closing the page. **End session** releases file processing resources. Playback and download links for completed clips remain until removed or the page is closed.

Serve the contents of `dist` over localhost or HTTPS. Serve .wasm as application/wasm and .mjs as JavaScript. For multithreaded WASM use the two isolation headers in [serve.mjs](serve.mjs). The local server supports offline use after building. Camera mode prefers WebGPU for visual features and falls back to WASM if unavailable. The separator and file mode use WASM. File decoding depends on browser support. Longer files and difficult overlaps are best checked using the offline Python API.

## Tests

Run `npm test` for DSP and selection tests. With the local server running, Chrome installed and the two-person speech fixture prepared as in the [offline guide](../docs/offline.zh-CN.md), run `npm run test:browser`. FFmpeg prepares a simulated camera stream from the fixture. The browser test uses no physical devices. Outputs go to the project's .validation/web directory.


## Performance checks

With the local app running, use `node test/throughput.mjs` to compare cached and full visual encoding, and `node test/monitor.mjs` for simulated playback coverage. Set `DUAL=1` for the second-speaker mode. Run `node test/quality.mjs` for a fixed-window speech comparison using the pair fixture and both reference WAVs. See [measurements and limitations](../docs/web-performance.zh-CN.md).
