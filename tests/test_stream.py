"""Threaded streaming contracts using deterministic face crops and model stubs."""

import wave
from threading import Event

import numpy as np
import pytest

from deeptalk_falcon.face import Point, Track
from deeptalk_falcon.live import Monitor, Recorder
from deeptalk_falcon.stream import Stream

IMAGE = np.zeros((32, 64, 3), np.uint8)
IMAGE[:, :32] = 30
IMAGE[:, 32:] = 170


class Faces:
    def __init__(self):
        self.tracks = {}
        self.ids = [1, 2]

    def update(self, image, frame, start, end):
        for k in self.ids:
            x = (k - 1) * 32
            t = self.tracks.setdefault(k, Track(k, k, np.ones(1)))
            t.append(
                image,
                Point(frame, start, end, (x + 16.0, 16.0, 20.0), (x, 0, x + 32, 32)),
                k,
                1,
            )


class Echo:
    def infer(self, audio, lips):
        assert audio.shape == (32000,) and lips.shape == (50, 96, 96)
        return audio


def send(s, first, count, rate=16000):
    for j in range(first, first + count):
        s.append_video(IMAGE, j / 25)
        s.append_audio(
            np.full((rate // 25, 2), 8192, "int16"), (j + 1) / 25, sample_rate=rate
        )


def finish(s):
    s.flush()
    chunks = []
    while (c := s.read_audio(timeout=0)) is not None:
        if chunks:
            assert c.start_sample == chunks[-1].start_sample + len(chunks[-1].pcm)
        assert c.session_id == s.session_id and c.sample_rate == 16000
        chunks.append(c)
    return chunks


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_timeline(rate):
    t = Faces()
    with Stream(Echo(), t, max_pending=10) as s:
        send(s, 0, 1, rate)
        assert len(s.list_faces()) == 2 and s.read_audio(0) is None
        with pytest.raises(ValueError):
            s.select_face(3)
        assert s.select_face(1) == s.select_face(1)
        send(s, 1, 43, rate)
        chunks = finish(s)
        assert chunks[0].start_sample == 640
        assert all(c.face_id == 1 and c.status == "ok" for c in chunks)
        pcm = np.concatenate([c.pcm for c in chunks])
        assert len(pcm) + chunks[0].start_sample == 44 * 640
        np.testing.assert_allclose(pcm, 0.25, atol=0.001)
        assert len(t.tracks[1].segments[0]) == 1
        with pytest.raises(RuntimeError):
            s.append_video(IMAGE, 2)
    assert not s._thread.is_alive()
    s.close()


class Slow:
    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.seen = []

    def infer(self, audio, lips):
        self.seen.append((audio, lips))
        self.started.set()
        assert self.release.wait(3)
        return np.full(32000, lips[0, 0, 0] / 255, "f")


@pytest.mark.parametrize("back", [True, False])
def test_switch_inflight(back):
    model = Slow()
    with Stream(model, Faces()) as s:
        s.append_video(IMAGE, 0.0)
        old = s.select_face(1)
        s.append_audio(np.ones(640, "f"), 0.04)
        send(s, 1, 14)
        assert model.started.wait(1)
        gen = s.select_face(2)
        if back:
            gen = s.select_face(1)
        assert gen > old
        send(s, 15, 4)
        model.release.set()
        chunks = finish(s)
        assert s.stats["stale_results"] == 1
        assert all(c.generation == gen for c in chunks)
        assert chunks[-1].start_sample == 9600
        assert all(not c.pcm.any() for c in chunks[:-1])
        audio, lips = model.seen[-1]
        assert not audio[:22720].any()
        assert np.all(lips == (30 if back else 170))
        np.testing.assert_allclose(chunks[-1].pcm, (30 if back else 170) / 255)


def test_misses_and_recovery():
    t = Faces()
    with Stream(Echo(), t) as s:
        send(s, 0, 1)
        s.select_face(1)
        t.ids = [2]
        send(s, 1, 18)
        assert s.stats["state"] == "lost" and s.stats["face_id"] == 1
        lost = s.read_audio(0)
        assert lost.status == "gap" and not lost.pcm.any()
        assert s.read_audio(0).status == "lost"
        t.ids = [1, 2]
        send(s, 19, 2)
        assert s.stats["state"] == "lost"
        send(s, 21, 1)
        assert s.stats["state"] == "tracking"
        s.clear_selection()
        send(s, 22, 2)
        assert all(not c.pcm.any() for c in finish(s))
        assert s.stats["inferences"] == 0


def test_delayed_video_burst_cannot_restart_inference():
    with Stream(Echo(), Faces()) as s:
        send(s, 0, 1)
        s.select_face(1)
        for packet in range(3, 53):
            s.append_audio(np.ones(320, "f"), packet / 50)
        assert s.stats["state"] == "lost"

        for stamp in (0.08, 0.12, 0.16):
            s.append_video(IMAGE, stamp)
        assert s.stats["state"] == "lost"
        assert not s.list_faces()
        chunks = finish(s)
        assert sum(len(c.pcm) for c in chunks) == 16000
        assert all(c.status != "ok" and not c.pcm.any() for c in chunks)
        assert s.stats["inferences"] == 0


def test_recovery_requires_three_fresh_frames_at_gap_boundary():
    with Stream(Echo(), Faces()) as s:
        send(s, 0, 1)
        s.select_face(1)
        s.append_audio(np.ones(3200, "f"), 0.24)
        assert s.stats["state"] == "lost"

        # One sample beyond 120 ms is stale. Exactly 120 ms still counts.
        assert not s.append_video(IMAGE, 0.12 - 1 / 16000)
        assert s.append_video(IMAGE, 0.12)
        s.append_video(IMAGE, 0.16)
        assert s.stats["state"] == "lost"
        s.append_video(IMAGE, 0.20)
        assert s.stats["state"] == "tracking"
        assert finish(s)[-1].status == "ok"


def test_overload():
    model = Slow()
    with Stream(model, Faces(), max_pending=1, max_output=1) as s:
        send(s, 0, 1)
        s.select_face(2)
        send(s, 1, 15)
        assert model.started.wait(1)
        send(s, 16, 55)
        assert (
            s.stats["pending"] == 1
            and s.stats["skipped_windows"] == 2
            and s.stats["merged_windows"] == 2
        )
        model.release.set()
        chunks = finish(s)
        assert s.stats["dropped_chunks"] >= 1
        assert all(c.status == "gap" and not c.pcm.any() for c in chunks[:-1])
        assert chunks[-1].status == "ok"
        assert sum(len(c.pcm) for c in chunks) == 70 * 640


def test_worker_error_and_invalid_input():
    class Broken:
        def infer(self, *args):
            raise ValueError("bad weights")

    with Stream(Broken(), Faces()) as s:
        with pytest.raises(ValueError):
            s.append_audio(np.array([np.nan]), 0)
        send(s, 0, 1)
        with pytest.raises(ValueError):
            s.append_video(IMAGE, 0)
        with pytest.raises(ValueError):
            s.append_audio(np.zeros(640), 0.04)
        s.select_face(1)
        send(s, 1, 2)
        with pytest.raises(RuntimeError, match="inference failed"):
            s.flush()
        with pytest.raises(RuntimeError):
            s.read_audio(0)


def test_recorder_and_callback(tmp_path):
    with Stream(Echo(), Faces()) as s:
        send(s, 0, 1)
        s.select_face(1)
        send(s, 1, 15)
        c = s.read_audio(timeout=1)
        recorder = Recorder(tmp_path)
        recorder.select(1)
        recorder.write(c)
        recorder.close()
        with wave.open(str(tmp_path / "001_face_1.wav")) as w:
            assert w.getframerate() == 16000 and w.getnframes() == 8000
        play = Monitor(s)
        play.blocks.append(c)
        buf = np.ones((320, 1), "f")
        play.play(buf, 320, None, None)
        assert np.all(buf == 0.25)
        s.select_face(2)
        play.play(buf, 320, None, None)
        assert not buf.any()


def test_audio_gap_and_stopped_video():
    with Stream(Echo(), Faces()) as s:
        send(s, 0, 1)
        s.select_face(1)
        send(s, 1, 2)
        s.append_audio(bytes(1280), 0.5)
        assert s.stats["state"] == "lost"
        assert not s.list_faces()
        chunks = finish(s)
        assert sum(len(c.pcm) for c in chunks) == 8000 - 640
        assert all(not c.pcm.any() for c in chunks)


@pytest.mark.parametrize(
    "rate,count", [(48000, 20), (44100, 72), (8000, 16), (48000, 101)]
)
def test_tiny_tail(rate, count):
    with Stream(Echo(), Faces()) as s:
        s.append_video(IMAGE, 0.0)
        s.select_face(1)
        s.append_audio(np.full(count, 0.5, "f"), count / rate, sample_rate=rate)
        chunks = finish(s)
        assert len(chunks) == 1 and len(chunks[0].pcm) == round(count * 16000 / rate)
        np.testing.assert_allclose(chunks[0].pcm, 0.5, atol=0.001)


def test_compatibility():
    from types import SimpleNamespace

    from deeptalk_falcon import AudioChunk, LiveFace
    from deeptalk_falcon.stream import _bgr

    data = np.array([[[255, 50, 10, 0]]], np.uint8)
    v = SimpleNamespace(
        width=1, height=1, data=data.tobytes(), type=SimpleNamespace(name="RGBA")
    )
    np.testing.assert_array_equal(_bgr(v), [[[10, 50, 255]]])
    packet = SimpleNamespace(
        mono_samples=lambda: np.full(640, 8192, "int16"), sample_rate=16000
    )
    with Stream(Echo(), Faces()) as s:
        face = s.append_video(IMAGE, 0)[0]
        assert isinstance(face, LiveFace)
        s.select_face(face.id)
        s.append_audio(packet, 0.04)
        c = finish(s)[0]
        assert isinstance(c, AudioChunk)
        np.testing.assert_allclose(c.pcm, 0.25)


def test_no_frames_or_selection():
    with Stream(Echo(), Faces()) as s:
        s.append_audio(bytes(640), 0.02)
        assert s.read_audio(timeout=0.001) is None
        assert finish(s) == []
    with Stream(Echo(), Faces()) as s:
        assert finish(s) == []


def test_queued_selection_is_not_replayed():
    with Stream(Echo(), Faces()) as s:
        send(s, 0, 1)
        s.select_face(1)
        send(s, 1, 15)
        with s._cv:
            assert s._cv.wait_for(lambda: len(s._output) > 0, 1)
        s.select_face(2)
        assert s.read_audio(0) is None
        send(s, 16, 2)
        out = finish(s)
        assert out[-1].face_id == 2 and out[-1].status == "ok"
        assert all(not any(c.pcm) for c in out[:-1])


def test_queued_hops_merge_without_losing_samples():
    class DelayedEcho(Slow):
        def infer(self, audio, lips):
            self.started.set()
            assert self.release.wait(3)
            return audio

    model = DelayedEcho()
    with Stream(model, Faces(), max_pending=1) as s:
        pcm = np.arange(25600, dtype="f") / 25600
        for i in range(40):
            s.append_video(IMAGE, i / 25)
            if i == 0:
                s.select_face(1)
            s.append_audio(pcm[i * 640 : (i + 1) * 640], (i + 1) / 25)
            if i == 14:
                assert model.started.wait(1)
        assert s.stats["merged_windows"] == 1 and s.stats["skipped_windows"] == 0
        model.release.set()
        chunks = finish(s)
        assert [len(c.pcm) for c in chunks] == [8000, 8000, 8000, 1600]
        np.testing.assert_allclose(
            np.concatenate([c.pcm for c in chunks]), pcm, atol=1e-6
        )


def test_blocked_reader_wakes_on_close_and_flush():
    from concurrent.futures import ThreadPoolExecutor

    for action in ("close", "flush"):
        with (
            Stream(Echo(), Faces()) as s,
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            reader = executor.submit(s.read_audio, 2.0)
            getattr(s, action)()
            assert reader.result(timeout=1) is None


def test_resampler_boundary_does_not_leak_old_target():
    with Stream(Echo(), Faces()) as s:
        send(s, 0, 1, rate=48000)
        s.select_face(1)
        send(s, 1, 1, rate=48000)
        s.select_face(2)
        for i in (2, 3):
            s.append_video(IMAGE, i / 25)
            s.append_audio(np.zeros(1920, "f"), (i + 1) / 25, sample_rate=48000)
        parts = finish(s)
        assert parts[-1].start_sample == 1280
        assert all(not x.pcm.any() for x in parts)


def test_demo_without_devices(monkeypatch, tmp_path):
    """Drive the real camera loop with deterministic capture and simulated clicks."""
    import sys
    from types import SimpleNamespace

    from deeptalk_falcon import live

    stream = Stream(Echo(), Faces())

    class Camera:
        i = 0
        released = False

        def set(self, *a):
            pass

        def isOpened(self):
            return True

        def release(self):
            self.released = True

        def read(self):
            self.i += 1
            now = self.i / 25
            mic.callback(
                np.full((640, 1), 0.25, "f"),
                640,
                SimpleNamespace(currentTime=now, inputBufferAdcTime=now - 0.04),
                None,
            )
            return True, IMAGE.copy()

    class Mic:
        active = True

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stop()

        def stop(self):
            self.active = False

    camera = Camera()
    mic = Mic()

    def new_input(**kwargs):
        mic.callback = kwargs["callback"]
        return mic

    def wait(ms):
        if camera.i in (1, 28):
            camera.mouse(
                live.cv2.EVENT_LBUTTONDOWN, 12 if camera.i == 1 else 42, 10, None, None
            )
        if camera.i == 55:
            return ord("q")
        # Give the worker a deterministic turn independent of hardware speed.
        with stream._cv:
            assert stream._cv.wait_for(lambda: not stream._jobs and not stream._busy, 1)
        return -1

    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(
            InputStream=new_input,
            query_devices=lambda *a: {"default_samplerate": 16000},
        ),
    )
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: camera.i / 25))
    monkeypatch.setattr(
        live,
        "FalconExtractorFactory",
        lambda **kw: SimpleNamespace(
            create=lambda: SimpleNamespace(open_stream=lambda: stream)
        ),
    )
    for name, func in {
        "VideoCapture": lambda *a: camera,
        "namedWindow": lambda *a: None,
        "destroyWindow": lambda *a: None,
        "imshow": lambda *a: None,
        "waitKey": wait,
        "getWindowProperty": lambda *a: 1,
        "setMouseCallback": lambda _, f: setattr(camera, "mouse", f),
    }.items():
        monkeypatch.setattr(live.cv2, name, func)
    dest = tmp_path / "record"
    monkeypatch.setattr(sys, "argv", ["demo", "--record", str(dest)])
    live.main()
    assert camera.released and not mic.active and not stream._thread.is_alive()
    assert sorted(p.name for p in dest.iterdir()) == [
        "001_face_1.wav",
        "002_face_2.wav",
    ]
    for path in dest.iterdir():
        with wave.open(str(path)) as rec:
            assert rec.getnframes() >= 8000
            assert rec.getnchannels() == 1 and rec.getframerate() == 16000
