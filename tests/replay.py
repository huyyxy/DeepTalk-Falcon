"""Wall-clock end-to-end P2 test with the offline pair fixture."""

import argparse
import json
import time
import wave
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from deeptalk_falcon import FalconExtractorFactory
from deeptalk_falcon.media import audio_file, image_of, video_frames


def reference_correlations(path, out):
    """One cycle including transition gaps. References are demo estimates."""
    from scipy.io import wavfile

    refs = []
    for name in ("falcon.wav", "medium-falcon.wav"):
        rate, pcm = wavfile.read(path.with_name(name))
        assert rate == 16000 and pcm.ndim == 1
        refs.append(pcm[: len(out)])
    return {
        label: np.corrcoef([pcm[lo:hi] for pcm in (out, *refs)])[0, 1:].tolist()
        for label, lo, hi in (
            ("left", 0, 64000),
            ("left_recovered", 97280, 128000),
            ("right", 128000, len(out)),
        )
    }


def run(repeats=1, output=None, compare=False):
    path = Path(".validation/pair.mkv")
    extractor = FalconExtractorFactory().create()
    emitted = []
    timings = []
    latency = []
    first = None
    with TemporaryFile() as src, extractor.open_stream() as stream:
        origin, n = audio_file(path, src)
        src.seek(0)
        audio = np.frombuffer(src.read(n * 4), dtype="f")
        assert n == 256 * 640

        def drain():
            nonlocal first
            while (chunk := stream.read_audio(timeout=0)) is not None:
                assert chunk.generation == stream.generation
                assert chunk.start_sample == (
                    0
                    if not emitted
                    else emitted[-1].start_sample + len(emitted[-1].pcm)
                )
                if chunk.status == "ok":
                    if first is None:
                        first = time.monotonic() - start
                    latency.append(
                        time.monotonic() - start - chunk.start_sample / 16000
                    )
                    timings.append(stream.stats["last_inference_ms"])
                emitted.append(chunk)

        for repeat in range(repeats):
            if repeat and repeat % 6 == 0:
                print("cycles", repeat, stream.stats, flush=True)
            for i, s, e, frame in video_frames(path, origin, n):
                pos = repeat * n + s
                image = image_of(frame)
                if pos == 0:
                    start = time.monotonic()
                time.sleep(max(0, start + pos / 16000 - time.monotonic()))
                faces = stream.append_video(image, create_time=pos / 16000)
                if pos == 0:
                    a, b = [f.id for f in sorted(faces, key=lambda f: f.box[0])]
                    stream.select_face(a)
                if i == 200:
                    stream.select_face(b)
                if i == 0 and repeat:
                    stream.select_face(a)
                for j in (0, 320):
                    end = (pos + j + 320) / 16000
                    time.sleep(max(0, start + end - time.monotonic()))
                    stream.append_audio(audio[s + j : s + j + 320], create_time=end)
                    drain()
        stream.flush()
        drain()
        out = np.concatenate([chunk.pcm for chunk in emitted])
        assert len(out) == n * repeats
        print(
            "samples",
            len(out),
            "elapsed",
            time.monotonic() - start,
            "stats",
            stream.stats,
            flush=True,
        )
        for k in range(repeats):
            y = out[k * n : (k + 1) * n]
            assert (
                np.any(y[:64000])
                and not y[64000:96000].any()
                and np.any(y[100000:128000])
                and np.any(y[128000:])
            )
        assert all(
            c.face_id == (a if c.start_sample % n < 128000 else b)
            for c in emitted
            if c.status == "ok"
        )
        print(
            json.dumps(
                dict(
                    stream.stats,
                    seconds=len(out) / 16000,
                    wall=time.monotonic() - start,
                    first_s=first,
                    chunk_start_latency_p95_s=np.percentile(latency, 95),
                    median_ms=np.median(timings),
                    delivered_p95_ms=np.percentile(timings, 95),
                    status_samples={
                        s: sum(len(c.pcm) for c in emitted if c.status == s)
                        for s in ("ok", "lost", "gap")
                    },
                ),
                indent=2,
            )
        )
        if compare:
            print(
                "First cycle correlation [left, right]",
                reference_correlations(path, out[:n]),
            )
        if output:
            with wave.open(str(output), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(
                    np.rint(np.clip(out, -1, 1) * 32767).astype("<i2").tobytes()
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--compare",
        action="store_true",
        help="Compare to both meeting reference WAVs using SciPy",
    )
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be positive")
    run(args.repeats, args.output, args.compare)
