"""CPU-only window experiments. Run from repo root after the aiui fixtures."""

import io
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper as nh
from scipy.io.wavfile import read

from deeptalk_falcon.face import Tracker, crop
from deeptalk_falcon.media import audio_file, image_of, video_frames
from deeptalk_falcon.runtime import Falcon, inverse, preprocess, spectrum

root = Path(sys.argv[1])
clock = time.perf_counter
threads = 4


def session(data):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(data, opt, providers=["CPUExecutionProvider"])


def shorten(n):
    """Change time axes, masks, index maps and running counts in memory only."""
    m = onnx.load("weights/falcon_separator.onnx")
    g = m.graph
    t = n * 5 + 1
    sizes = {old: (t + d - 1) // d for old, d in zip((251, 126, 63, 32), (1, 2, 4, 8))}
    for p, v in zip([*g.input, *g.output], [t, n, t + 1]):
        p.type.tensor_type.shape.dim[2].dim_value = v
    for w in g.initializer:
        a = nh.to_array(w)
        if a.shape == (251,) and a.dtype == np.int64:
            b = np.arange(t) * n // t
        elif (
            a.dtype == np.int64
            and a.size in (3, 4)
            and a.ndim == 1
            and np.isin(a, list(sizes)).any()
        ):
            b = np.array([sizes.get(x, x) for x in a], dtype=a.dtype)
        elif (
            a.ndim == 4 and a.shape[1] == 1 and a.shape[2] in sizes and a.shape[3] == 1
        ):
            b = a[:, :, : sizes[a.shape[2]], :]
        elif (
            a.ndim == 2
            and a.shape[0] in sizes
            and a.shape[0] == a.shape[1]
            and np.isneginf(a).any()
        ):
            k = sizes[a.shape[0]]
            b = a[:k, :k]
        else:
            continue
        w.CopyFrom(nh.from_array(b, w.name))
    onnx.checker.check_model(m, full_check=True)
    return session(m.SerializeToString())


def fixture(folder):
    src = folder / "pair.mkv"
    buf = io.BytesIO()
    origin, length = audio_file(src, buf)
    mix = np.frombuffer(buf.getvalue(), dtype="f")[:length]
    tr = Tracker(Path("weights/Pikachu"))
    lips = np.zeros((2, 256, 96, 96), np.uint8)
    for i, s, e, frame in video_frames(src, origin, length):
        image = image_of(frame)
        tr.update(image, i, s, e)
        if 100 <= i < 150:
            continue
        assert s == 640 * i
        for j in (0, 1):
            pt = tr.tracks[j + 1].last
            assert pt.frame == i and (pt.box[0] < 360) == (j == 0)
            lips[j, i] = crop(image, pt.roi)
    refs = np.stack(
        [read(folder / f"{name}falcon.wav")[1][:length] for name in ("", "medium-")]
    )
    return mix, lips, refs


def run(mix, lips, n, hop, cached, sep):
    out = np.zeros_like(mix)
    stats = []
    for lo in (0, 150):
        prev = tail = None
        for start in range(lo, lo + 68, hop):
            begin = clock()
            end = start + hop + 2
            base = end - n
            audio = np.zeros(n * 640, "f")
            audio[(max(lo, base) - base) * 640 :] = mix[max(lo, base) * 640 : end * 640]
            mouth = lips[np.maximum(np.arange(base, end), lo)]
            x = (
                preprocess(mouth)
                if n == 50
                else ((mouth[:, 4:92, 4:92].astype("f") / 255 - 0.421) / 0.165)[
                    None, None
                ]
            )
            a = clock()
            if cached:
                stack = np.lib.stride_tricks.sliding_window_view(
                    np.pad(x[0, 0], ((2, 2), (0, 0), (0, 0))), 5, axis=0
                ).transpose(0, 3, 1, 2)
                dirty = np.ones(n, bool)
                v = np.empty((1, 512, n), "f")
                if prev is not None:
                    last, features = prev
                    dirty[:-hop] = np.any(stack[:-hop] != last[hop:], axis=(1, 2, 3))
                    v[:, :, :-hop] = features[:, :, hop:]
                if dirty.any():
                    v[:, :, dirty] = spatial.run(
                        None, {"mouth": np.ascontiguousarray(stack[dirty])}
                    )[0]
                prev = stack, v
                frames = dirty.sum()
            else:
                v = full.visual.run(None, {"mouth": x})[0]
                frames = n
            b = clock()
            spec = (
                spectrum(audio)
                if n == 50
                else np.ascontiguousarray(
                    spectrum(np.pad(audio, (0, 32000 - len(audio)), mode="reflect"))[
                        :, :, : n * 5 + 1
                    ]
                )
            )
            c = clock()
            y = sep.run(None, {"spectrum": spec, "visual": v})[0]
            d = clock()
            z = inverse(y) if n == 50 else istft(y, n)
            p = (n - hop - 2) * 640
            block = z[p : p + 640 * hop].copy()
            if tail is not None:
                block[:320] += (tail - block[:320]) * np.linspace(1, 0, 320, dtype="f")
            tail = z[p + 640 * hop : p + 640 * hop + 320]
            out[start * 640 : (start + hop) * 640] = block
            finish = clock()
            stats.append(
                [frames, 1000 * (b - a), 1000 * (d - c), 1000 * (finish - begin)]
            )
    return out, np.array(stats)


def istft(y, n):
    from deeptalk_falcon.runtime import WINDOW

    frames = np.fft.irfft(y[0, 0] + 1j * y[0, 1]).astype("f") * WINDOW
    out = np.zeros((len(frames) + 1) * 128, "f")
    gain = np.zeros_like(out)
    for i, f in enumerate(frames):
        sl = slice(i * 128, i * 128 + 256)
        out[sl] += f
        gain[sl] += WINDOW**2
    return out[128 : 128 + n * 640] / gain[128 : 128 + n * 640]


def score(y, refs):
    idx = np.r_[:68, 150:218]
    t, u, z = np.vstack([refs, y]).astype(float).reshape(3, -1, 640)[:, idx]
    a, b, c = (np.mean(x * x, axis=1) > 1e-5 for x in (t, u, z))
    x, r, w = (v[a & b].ravel() for v in (t, u, z))
    g, h = np.linalg.lstsq(np.stack([x, r], 1), w, rcond=None)[0]
    return [
        f"{20 * np.log10(abs(h / g)):.2f}",
        f"{w @ x / np.linalg.norm(w) / np.linalg.norm(x):.4f}",
        f"{g:.4f}",
        f"{(c & a).sum()}/{a.sum()}",
        f"{(c & ~a & b).sum()}/{(~a & b).sum()}",
    ]


if __name__ == "__main__":
    full = Falcon("weights", threads)
    spatial = session(str(root / "web/dist/models/falcon_visual.onnx"))
    short = {n: shorten(n) for n in (25, 15)}
    data = [
        fixture(folder) for folder in [Path(".validation"), root / "40", root / "80"]
    ]
    print(
        "offset face frames hop cache calls fresh visual50 sep50 total50 total95 rtf err_vs_full ratio corr gain cover false",
        file=sys.stderr,
    )
    aggregate = {}
    for offset, (mix, lips, refs) in zip([0, 40, 80], data):
        for j in (0, 1):
            for n, hop, cache in [
                (50, 10, False),
                (50, 10, True),
                (25, 10, True),
                (15, 10, True),
                (15, 5, True),
            ]:
                out, stats = run(
                    mix, lips[j], n, hop, cache, short.get(n, full.separator)
                )
                aggregate.setdefault((n, hop, cache), []).append(stats)
                if not cache:
                    orig = out
                err = np.linalg.norm(orig - out) / np.linalg.norm(orig)
                print(
                    offset,
                    j + 1,
                    n,
                    hop,
                    int(cache),
                    len(stats),
                    int(sum(stats[:, 0])),
                    *(f"{x:.1f}" for x in np.median(stats[:, 1:], axis=0)),
                    f"{np.percentile(stats[:, 3], 95):.1f}",
                    f"{stats[:, 3].mean() / (hop * 40):.3f}",
                    f"{err:.2g}" if n == 50 else "-",
                    *score(out, refs[:: 1 if j == 0 else -1]),
                    file=sys.stderr,
                    flush=True,
                )

    for (n, hop, cache), runs in aggregate.items():
        s = np.vstack(runs)
        print(
            "all",
            0,
            n,
            hop,
            int(cache),
            len(s),
            int(sum(s[:, 0])),
            *(f"{x:.1f}" for x in np.median(s[:, 1:], axis=0)),
            f"{np.percentile(s[:, 3], 95):.1f}",
            f"{s[:, 3].mean() / (hop * 40):.3f}",
            *["-"] * 6,
            file=sys.stderr,
        )
