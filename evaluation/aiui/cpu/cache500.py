"""Match Python's 500 ms grid, including the half-frame shift at every hop."""

import sys
from pathlib import Path

import bench
import numpy as np

from deeptalk_falcon.media import HOP, LEFT, nearest_indices
from deeptalk_falcon.runtime import Falcon, inverse, preprocess, spectrum


def cached(session, mouth, ids, previous):
    # IDs here are immutable source frame indices within one uninterrupted face.
    # Distinct marker for zero padding after normalization.
    indices = np.pad(ids, (2, 2), constant_values=-1)
    keys = [tuple(indices[i : i + 5]) for i in range(50)]
    unique = {}
    for i, key in enumerate(keys):
        if key not in previous:
            unique[key] = i
    if unique:
        x = np.pad(preprocess(mouth)[0, 0], ((2, 2), (0, 0), (0, 0)))
        batch = np.stack([x[i : i + 5] for i in unique.values()])
        values = session.run(None, {"mouth": batch})[0][0]
        previous.update(zip(unique, values.T))
    features = np.stack([previous[k] for k in keys], axis=1)[None]
    return features, {k: previous[k] for k in keys}, len(unique)


def main():
    model = Falcon("weights", 4)
    vision = bench.session(str(bench.root / "web/dist/models/falcon_visual.onnx"))
    print("offset face start_ms hop fresh base_ms cached_ms max_abs", file=sys.stderr)
    for offset in (0, 40, 80):
        mix, lips, _ = bench.fixture(
            bench.root / str(offset) if offset else Path(".validation")
        )
        for face, track in enumerate(lips):
            for lo in (0, 96000):
                memory = {}
                for i in range(6):
                    base = lo + i * HOP - LEFT
                    end = base + 32000
                    times = np.arange(lo, end, 640)
                    ids = times[nearest_indices(times, base)] // 640
                    mouth = track[ids]
                    audio = np.zeros(32000, "f")
                    audio[max(lo - base, 0) :] = mix[max(base, lo) : end]
                    times_ms = {}
                    for mode in (0, 1) if (face + i) % 2 else (1, 0):
                        start = bench.clock()
                        if mode:
                            v, memory, fresh = cached(vision, mouth, ids, memory)
                            estimate = inverse(
                                model.separator.run(
                                    None, {"spectrum": spectrum(audio), "visual": v}
                                )[0]
                            )
                        else:
                            reference = model.infer(audio, mouth)
                        times_ms[mode] = (bench.clock() - start) * 1000
                    error = np.max(abs(estimate - reference))
                    assert error < 1e-4
                    print(
                        offset,
                        face + 1,
                        lo // 16,
                        i,
                        fresh,
                        round(times_ms[0], 2),
                        round(times_ms[1], 2),
                        error,
                        file=sys.stderr,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
