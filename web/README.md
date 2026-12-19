# DeepTalk-Falcon Web

[中文开发指南](../docs/web-dev.md) · [Live Demo](https://huyyxy.github.io/DeepTalk-Falcon/) · [ONNX Model Guide](../docs/onnx.md)

Pick anyone on camera to tune out the room and hear just their voice. Capture, face tracking, and ONNX inference all run locally in your browser (WebGPU for visual encoding + multithreaded WASM for voice separation). Live sessions do not record or upload audio. For batch video export, see the [Python CLI & SDK guide](../docs/python-sdk.md).

## Run Locally

Requires Python 3.10+ (for model download) and Node.js 22+. Run from the `web/` directory:

```sh
python3 ../tools/download_models.py
npm ci
npm run build
npm start
```

Open `http://127.0.0.1:8173/` in desktop Chrome, switch to **EN**, put on headphones, and click **Start listening**. Click any detected face or person card to focus on their voice. Use **Mirror** to flip the camera view, and enable **Block nearby voices** when two people stay in view (adds slight latency).

## Development & Testing

- **Rebuild after editing `src/`**: Run `npm run build` and refresh (`npm start` serves `dist/`). The [InspireFace WASM runtime](native/README.md) is precompiled.
- **Unit tests**: `npm test` (no server needed).
- **Browser E2E tests**: Install desktop Chrome and FFmpeg, prepare `.validation/pair.mkv` (see [Python guide](../docs/python-sdk.md#4-测试与双人样例)), keep `npm start` running, then run `npm run test:browser`.

## Deployment

Serve `dist/` over HTTPS or `localhost`:

- Serve `.wasm` as `application/wasm` and `.mjs` as `text/javascript`.
- For multithreaded WASM, set COOP/COEP headers (`same-origin` / `require-corp`, see [serve.mjs](serve.mjs)). On GitHub Pages, `start.js` registers `isolation.js` automatically to enable cross-origin isolation.
- Production Pages releases are triggered automatically by pushing a `v*` tag (`.github/workflows/pages.yml`).
