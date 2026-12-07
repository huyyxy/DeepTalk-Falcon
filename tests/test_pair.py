"""Integration test, run tests/make_pair.sh after fetching the meeting fixtures."""

import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from deeptalk_falcon import FalconExtractorFactory

ROOT = Path(".validation")


@pytest.mark.skipif(
    not (ROOT / "pair.mkv").is_file(), reason="Build optional meeting fixture first"
)
def test_pair(tmp_path):
    from scipy.io import wavfile

    model = FalconExtractorFactory().create()
    with model.open_file(ROOT / "pair.mkv") as video:
        with pytest.raises(InterruptedError):
            video.list_faces(progress=lambda _: False)
        faces = sorted(video.list_faces(), key=lambda f: f.box[0])
        assert len(faces) == 2
        a, b = faces
        assert a.intervals == ((0.0, 4.0), (6.0, 10.24)) and b.intervals == (
            (0.0, 10.24),
        )
        assert a.thumbnail.shape == (112, 112, 3)
        assert faces == sorted(video.list_faces(), key=lambda f: f.box[0])
        with pytest.raises(ValueError):
            video.select_face(999)
        video.select_face(a.id)
        video.clear_selection()
        with pytest.raises(ValueError):
            video.export_wav(tmp_path / "none.wav")
        left, right = [
            wavfile.read(ROOT / name)[1][:163840].copy()
            for name in ("falcon.wav", "medium-falcon.wav")
        ]
        left[64000:96000] = 0
        for f, target, other in [(a, left, right), (b, right, left)]:
            video.select_face(f.id)
            path = tmp_path / f"{f.id}.wav"
            report = video.export_wav(path)
            assert report.face_id == f.id and report.duration_s == 10.24
            with wave.open(str(path), "rb") as wav:
                assert (
                    wav.getframerate(),
                    wav.getnchannels(),
                    wav.getnframes(),
                    wav.getsampwidth(),
                ) == (16000, 1, 163840, 2)
                x = np.frombuffer(wav.readframes(163840), "<i2")
            if f == a:
                assert report.missing_intervals == ((4.0, 6.0),)
                assert not x[64000:96000].any()
            else:
                assert not report.missing_intervals and x[64000:96000].any()
            _, own, wrong = np.corrcoef([x, target, other])[0]
            print(f.id, own, wrong)
            assert own > wrong + 0.2 and own > 0.5
            with pytest.raises(FileExistsError):
                video.export_wav(path)
    with pytest.raises(RuntimeError):
        video.list_faces()
    assert "torch" not in sys.modules


@pytest.mark.skipif(
    not (ROOT / "pair.mkv").is_file(), reason="Build optional meeting fixture first"
)
def test_stream_crossing_and_replacement():
    """Move real face crops across the frame, then replace one in place."""
    import cv2

    from deeptalk_falcon.face import Tracker
    from deeptalk_falcon.stream import Stream

    video = cv2.VideoCapture(str(ROOT / "pair.mkv"))
    try:
        ok, image = video.read()
        assert ok
    finally:
        video.release()
    left, right = image[160:360, 60:260], image[160:360, 440:640]
    canvas = np.zeros((420, 600, 3), np.uint8)
    with Stream(None, Tracker(FalconExtractorFactory().resource)) as session:
        for i in range(41):
            x = i * 10
            canvas.fill(0)
            canvas[:200, x : x + 200] = left
            canvas[220:, 400 - x : 600 - x] = right
            faces = sorted(session.append_video(canvas, i / 25), key=lambda f: f.box[1])
            if i == 0:
                a, b = [f.id for f in faces]
                generation = session.select_face(a)
            assert [f.id for f in faces] == [a, b]
            assert session.generation == generation
        canvas.fill(0)
        canvas[:200, 400:] = right
        for i in range(41, 51):
            faces = session.append_video(canvas, i / 25)
            assert a not in [f.id for f in faces]
        assert [f.id for f in faces] == [b]
        assert session.stats["state"] == "lost" and session.stats["face_id"] == a
        canvas[:200, 400:] = left
        for i in range(10):
            faces = session.append_video(canvas, 65 + i / 25)
        assert len(faces) == 1 and faces[0].id > max(a, b)
        assert session.stats["state"] == "lost"
        session.select_face(faces[0].id)
        assert session.stats["state"] == "tracking"
