# InspireFace browser runtime

The face worker loads the checked-in ES module and WebAssembly binary in `runtime/`. The static build copies them beside the ONNX runtime and serves the downloaded `weights/Pikachu` resource from the same origin. No native compiler is required for deployment.

To rebuild the runtime, install Emscripten 6.0.2, CMake and Ninja. Use the following source revisions, then run `build.sh` from this directory. The build uses a single-threaded MNN CPU backend in a dedicated worker.

```sh
git clone https://github.com/HyperInspire/InspireFace.git /tmp/isf-source
git -C /tmp/isf-source checkout fb12ebedbb3b4f57756188e8d3ec8928adba8cbf
git clone https://github.com/tunmx/inspireface-3rdparty.git /tmp/isf-source/3rdparty
git -C /tmp/isf-source/3rdparty checkout 4f30a305ffdd3d3034d3932ee256f580c321d2f1
git -C /tmp/isf-source/3rdparty submodule update --init --recursive
./build.sh /tmp/isf-source /tmp/isf-wasm-build
```

The bridge keeps the current RGBA frame alive while InspireFace tracks faces and extracts features for each valid detection. Feature vectors and history stay in worker memory. Each session owns a separate worker. The Falcon bridge uses nine floats per row for native ID, box and both mouth corners. It marks invalid landmarks with negative coordinates.
