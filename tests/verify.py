"""CPU regression checks and optional headless Chrome / ORT Web parity test."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from deeptalk_falcon.runtime import Falcon, inverse, preprocess, spectrum


def browser(dist, mouth, spec, visual, target):
    from playwright.sync_api import sync_playwright

    dist = Path(dist)
    resources = {
        p.name: p
        for p in [
            *Path("weights").glob("*.onnx"),
            dist / "ort.wasm.min.js",
            dist / "ort-wasm-simd-threaded.mjs",
            dist / "ort-wasm-simd-threaded.wasm",
        ]
    }
    inputs = {"mouth": mouth, "spectrum": spec, "visual": visual, "target": target}

    def route(r):
        key = r.request.url.split("/")[-1]
        if not key:
            r.fulfill(
                body='<script src="/ort.wasm.min.js"></script>',
                content_type="text/html",
            )
        elif key in inputs:
            r.fulfill(
                body=inputs[key].tobytes(), content_type="application/octet-stream"
            )
        elif key in resources:
            r.fulfill(
                path=str(resources[key]),
                content_type="text/javascript"
                if key.endswith("js")
                else "application/wasm"
                if key.endswith("wasm")
                else "application/octet-stream",
            )
        else:
            r.abort()

    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", headless=True)
        print("Chrome", b.version)
        page = b.new_page()
        page.route("**/*", route)
        page.goto("http://localhost:8088/")
        result = page.evaluate("""async () => {
          ort.env.wasm.numThreads=1;
          const read=async k=>new Float32Array(await (await fetch('/'+k)).arrayBuffer());
          const make=k=>ort.InferenceSession.create('/falcon_'+k+'.onnx',{executionProviders:['wasm']});
          const v=await make('visual'), s=await make('separator');
          const mouth=new ort.Tensor('float32',await read('mouth'),[1,1,50,88,88]);
          const spectrum=new ort.Tensor('float32',await read('spectrum'),[1,3,251,129]);
          const start=performance.now();
          const {visual}=await v.run({mouth});
          const {target}=await s.run({spectrum,visual});
          const ms=performance.now()-start;
          async function diff(k,t) {
            const ref=await read(k);
            let sum=0,energy=0,peak=0;
            if(ref.length!==t.data.length) throw Error('size');
            for(let i=0;i<ref.length;i++){
              const d=t.data[i]-ref[i];sum+=d*d;energy+=ref[i]**2;peak=Math.max(peak,Math.abs(d));
            }
            return [Math.sqrt(sum/energy),peak];
          }
          return {ms,visual:await diff('visual',visual),target:await diff('target',target)};
        }""")
        print("WASM relative L2 / max abs", result)
        assert result["visual"][0] < 1e-4 and result["target"][0] < 1e-3
        b.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--web-dist")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    model = Falcon("weights")
    x = (rng.normal(size=32000) * 0.05).astype("f")
    lips = rng.integers(0, 256, (50, 96, 96), dtype="uint8")
    spec = spectrum(x)
    np.testing.assert_allclose(inverse(spec), x, atol=1e-6)
    mouth = preprocess(lips)
    v = model.visual.run(None, {"mouth": mouth})[0]
    y = model.separator.run(None, {"spectrum": spec, "visual": v})[0]
    assert v.shape == (1, 512, 50) and y.shape == (1, 2, 252, 129)
    out = inverse(y)
    assert out.std() > 1e-6 and not np.allclose(out, x)
    silent = model.infer(np.zeros_like(x), np.full_like(lips, 107))
    assert np.abs(silent).max() < 1e-3
    changed = model.infer(x, lips[::-1])
    assert np.linalg.norm(changed - out) > 1e-4
    times = []
    for _ in range(5):
        t = time.perf_counter()
        pred = model.infer(x, lips)
        times.append((time.perf_counter() - t) * 1000)
        np.testing.assert_allclose(pred, out, atol=1e-6)
    print(
        "CPU times ms",
        np.round(times, 1),
        "median",
        np.median(times),
        "silent peak",
        np.max(np.abs(silent)),
        flush=True,
    )
    if args.web_dist:
        browser(args.web_dist, mouth, spec, v, y)
    assert "torch" not in sys.modules


if __name__ == "__main__":
    main()
