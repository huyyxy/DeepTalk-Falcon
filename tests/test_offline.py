import wave
from io import BytesIO

import numpy as np
import pytest

from deeptalk_falcon import media, offline
from deeptalk_falcon.face import Point, Track


class Echo:
    def infer(self, audio, mouth):
        assert audio.shape == (32000,) and mouth.shape == (50, 96, 96)
        return audio


def timeline(times, n):
    pts = [
        Point(i, t, stop, (8.0, 8.0, 14.0), (0, 0, 16, 16))
        for i, (t, stop) in enumerate(zip(times, [*times[1:], n]))
    ]

    def frames():
        for p in pts:
            yield p.frame, p.sample, p.end, np.full((16, 16, 3), p.frame % 256, "uint8")

    return pts, frames


@pytest.mark.parametrize(
    "n,steps",
    [
        (231, [640]),
        (8000, [640]),
        (38517, [266, 267]),
        (91003, [365, 837, 301, 656]),
        (47455, [640]),
    ],
)
def test_windows(n, steps, monkeypatch):
    monkeypatch.setattr(media, "image_of", lambda x: x)
    times = [0]
    while times[-1] + steps[len(times) % len(steps)] < n:
        times.append(times[-1] + steps[len(times) % len(steps)])
    pts, frames = timeline(times, n)
    x = np.random.default_rng(4).normal(size=n).astype("f")
    blocks = list(media.windows(Echo(), BytesIO(x.tobytes()), pts, frames()))
    np.testing.assert_allclose(np.concatenate(blocks), x, atol=1e-6)


def test_export_errors_and_silence(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "image_of", lambda x: x)
    pts, frames = timeline([0, 640, 1280, 1920], 2411)
    monkeypatch.setattr(offline, "video_frames", lambda *args: frames())
    path = tmp_path / "source"
    path.write_bytes(b"abc")
    dest = tmp_path / "out.wav"
    with offline.Extractor(Echo(), None).open_file(path) as v:
        v._tracks = {1: Track(1, 1, np.ones(1), [pts[1:3]])}
        v._pcm = BytesIO(np.ones(2411, "f").tobytes())
        v.origin = 0
        v.length = 2411
        v.select_face(1)
        with pytest.raises(ValueError):
            v.export_wav(path, overwrite=True)
        with pytest.raises(InterruptedError):
            v.export_wav(dest, progress=lambda x: False)
        assert list(tmp_path.iterdir()) == [path]
        v.export_wav(dest)
        with wave.open(str(dest), "rb") as f:
            samples = np.frombuffer(f.readframes(2411), "<i2")
            assert len(samples) == 2411 and np.all(samples[640:1920] == 32767)
            assert not samples[:640].any() and not samples[1920:].any()
        path.write_bytes(b"abcd")
        with pytest.raises(RuntimeError):
            v.export_wav(dest, overwrite=True)
