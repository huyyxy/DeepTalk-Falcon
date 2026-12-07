"""Offline extraction with a reusable file-local face index."""

import os
import wave
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile

import numpy as np

from .face import SR, Tracker
from .media import audio_file, image_of, video_frames, windows
from .runtime import Falcon


@dataclass(frozen=True)
class ExportResult:
    path: Path
    face_id: int
    duration_s: float
    missing_intervals: tuple


class FalconExtractorFactory:
    def __init__(
        self,
        model="small",
        provider="cpu",
        *,
        model_dir=None,
        resource_path=None,
        threads=4,
    ):
        if model != "small" or provider != "cpu":
            raise ValueError("Only Falcon Small on CPU is supported")
        self.directory = Path(
            model_dir
            or os.getenv("DEEPTALK_FALCON_MODEL_DIR")
            or Path(__file__).resolve().parents[2] / "weights"
        )
        self.resource = Path(
            resource_path
            or os.getenv("INSPIREFACE_RESOURCE_PATH")
            or self.directory / "Pikachu"
        )
        self.threads = threads

    def create(self):
        return Extractor(Falcon(self.directory, self.threads), self.resource)


@dataclass
class Extractor:
    model: Falcon
    resource: Path

    def open_stream(self, *, max_pending=2, max_output=32):
        from .stream import Stream

        return Stream(
            self.model,
            Tracker(self.resource),
            max_pending=max_pending,
            max_output=max_output,
        )

    def open_file(self, path):
        return Video(self, path)


def fingerprint(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class Video:
    def __init__(self, extractor, path):
        self.extractor = extractor
        self.path = Path(path).resolve(strict=True)
        self.fingerprint = fingerprint(self.path)
        self._resources = ExitStack()
        self._pcm = None
        self._tracks = None
        self._selected = None
        self._closed = False

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._resources.close()
        self._tracks = None
        self._selected = None
        self._closed = True

    def _check(self):
        if self._closed:
            raise RuntimeError("File session closed")
        if fingerprint(self.path) != self.fingerprint:
            raise RuntimeError("Input changed. Reopen the file.")

    def list_faces(self, progress=None):
        self._check()
        if self._tracks is None:
            with ExitStack() as local:
                pcm = local.enter_context(TemporaryFile())
                self.origin, self.length = audio_file(self.path, pcm)
                tracker = Tracker(self.extractor.resource)
                with closing(
                    video_frames(self.path, self.origin, self.length)
                ) as frames:
                    for i, s, e, frame in frames:
                        tracker.update(image_of(frame), i, s, e)
                        if progress and progress(e / self.length) is False:
                            raise InterruptedError("Index cancelled")
                self._check()
                self._tracks = tracker.tracks
                self._pcm = pcm
                self._resources = local.pop_all()
        return [t.info() for t in self._tracks.values()]

    def select_face(self, face_id):
        self._check()
        if self._tracks is None:
            self.list_faces()
        if type(face_id) is not int or face_id not in self._tracks:
            raise ValueError(f"Unknown face ID: {face_id}")
        self._selected = face_id

    def clear_selection(self):
        self._check()
        self._selected = None

    def export_wav(self, path, *, overwrite=False, progress=None):
        self._check()
        if self._selected is None:
            raise ValueError("Select a face first")
        track = self._tracks[self._selected]
        path = Path(path).absolute()
        if path.resolve() == self.path:
            raise ValueError("Cannot overwrite the video")
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        if self.length * 2 + 44 >= 2**32:
            raise ValueError("Output exceeds WAV size limit")
        missing = []
        pos = 0

        def silence(dst, end):
            nonlocal pos
            if end > pos:
                missing.append((pos / SR, end / SR))
            while pos < end:
                n = min(end - pos, SR)
                dst.writeframesraw(bytes(2 * n))
                pos += n

        with ExitStack() as cleanup:
            tmp = cleanup.enter_context(
                NamedTemporaryFile(dir=path.parent, delete=False)
            )
            cleanup.callback(Path(tmp.name).unlink, missing_ok=True)
            with (
                tmp,
                wave.open(tmp, "wb") as dst,
                closing(video_frames(self.path, self.origin, self.length)) as frames,
            ):
                dst.setparams((1, 2, SR, self.length, "NONE", "not compressed"))
                for segment in track.segments:
                    silence(dst, segment[0].sample)
                    for block in windows(
                        self.extractor.model, self._pcm, segment, frames
                    ):
                        dst.writeframesraw(
                            np.rint(np.clip(block, -1, 1) * 32767)
                            .astype("<i2")
                            .tobytes()
                        )
                        pos += len(block)
                        if progress and progress(pos / self.length) is False:
                            raise InterruptedError("Export cancelled")
                silence(dst, self.length)
                if pos != self.length:
                    raise RuntimeError("Invalid output length")
            self._check()
            if overwrite:
                os.replace(tmp.name, path)
            else:
                os.link(tmp.name, path)
        return ExportResult(path, track.id, pos / SR, tuple(missing))
