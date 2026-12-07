"""Single-target streaming. All internal timestamps are 16 kHz sample ticks."""

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from uuid import uuid4

import av
import cv2
import numpy as np

from .face import GAP, SR, crop
from .media import FADE, GUARD, HOP, LEFT, nearest_indices


@dataclass(frozen=True)
class LiveFace:
    id: int
    box: tuple[int, int, int, int]
    last_seen: float
    thumbnail: np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class AudioChunk:
    pcm: np.ndarray = field(repr=False)
    start_sample: int
    face_id: int | None
    generation: int
    status: str
    session_id: str
    sample_rate: int = SR


@dataclass
class _Window:
    generation: int
    start: int
    count: int
    audio: np.ndarray
    lips: np.ndarray


def _mono(frame):
    if isinstance(frame, (bytes, bytearray, memoryview)):
        frame = np.frombuffer(frame, dtype="<i2")
    x = np.asarray(frame)
    if (
        x.ndim not in (1, 2)
        or not x.size
        or x.dtype not in (np.int16, np.float32, np.float64)
    ):
        raise ValueError(
            "Expected nonempty int16 or float audio [samples] or [samples,channels]"
        )
    if x.dtype == np.int16:
        x = x.astype("f") / 32768
    x = x.astype("f", copy=False)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite audio")
    return x


def _bgr(frame):
    """Accept BGR arrays, PyAV frames or DeepTalk-ASD packed video buffers."""
    if isinstance(frame, av.VideoFrame):
        return frame.to_ndarray(format="bgr24")
    if not isinstance(frame, np.ndarray) and hasattr(frame, "type"):
        name = frame.type.name
        h, w = frame.height, frame.width
        pixels = np.frombuffer(frame.data, np.uint8)
        if name in ("NV12", "I420"):
            return cv2.cvtColor(
                pixels.reshape(h * 3 // 2, w), getattr(cv2, "COLOR_YUV2BGR_" + name)
            )
        channels = {
            "RGB24": (2, 1, 0),
            "RGBA": (2, 1, 0),
            "BGRA": (0, 1, 2),
            "ARGB": (3, 2, 1),
            "ABGR": (1, 2, 3),
        }
        if name not in channels:
            raise ValueError(f"Unsupported video format {name}")
        frame = pixels.reshape(h, w, 3 if name == "RGB24" else 4)[:, :, channels[name]]
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or not frame.size
    ):
        raise ValueError("Expected a nonempty BGR uint8 image")
    return np.ascontiguousarray(frame)


def _now(t):
    return time.monotonic() if t is None else float(t)


class Stream:
    """One video producer, one audio producer, and one consumer. Flush ends input."""

    def __init__(self, model, tracker, *, max_pending=2, max_output=32):
        if not all(type(v) is int and v >= 1 for v in (max_pending, max_output)):
            raise ValueError("Queue capacities must be positive integers")
        self.session_id = uuid4().hex
        self._model = model
        self._tracker = tracker
        self._cv = threading.Condition()
        self._video_lock = threading.Lock()
        self._jobs = deque(maxlen=max_pending)
        self._output = deque(maxlen=max_output)
        self._faces = {}
        self._visible = {}
        self._lips = deque(maxlen=512)
        self._audio = np.empty(0, "f")
        self._source_end = self._origin = self._end = self._cursor = self._read = None
        self._video_time = self._epoch = None
        self._rate = self._resampler = None
        self._last_confirmation = None
        self._target = None
        self._generation = 0
        self._frame = 0
        self._state = "unselected"
        self._streak = 0
        self._busy = self._finished = self._closed = self._drained = False
        self._error = None
        self._durations = deque(maxlen=2048)
        self._stats = {
            "skipped_windows": 0,
            "merged_windows": 0,
            "dropped_chunks": 0,
            "stale_results": 0,
            "inferences": 0,
            "last_inference_ms": 0.0,
        }
        self._thread = threading.Thread(
            target=self._worker, name="falcon-" + self.session_id[:6], daemon=True
        )
        self._thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def generation(self):
        with self._cv:
            return self._generation

    @property
    def stats(self):
        with self._cv:
            return dict(
                self._stats,
                face_id=self._target,
                state=self._state,
                generation=self._generation,
                pending=len(self._jobs),
                available=len(self._output),
                p95_ms=float(np.percentile(self._durations, 95))
                if self._durations
                else 0.0,
            )

    def _check(self):
        if self._closed:
            raise RuntimeError("Stream closed")
        if self._error is not None:
            raise RuntimeError("Falcon inference failed") from self._error
        if self._finished:
            raise RuntimeError("Stream already flushed")

    def list_faces(self):
        with self._cv:
            return list(self._faces.values())

    def _put(self, start, pcm, status):
        if len(self._output) == self._output.maxlen:
            self._stats["dropped_chunks"] += 1
        self._output.append(
            AudioChunk(
                pcm,
                start - self._origin,
                self._target,
                self._generation,
                status,
                self.session_id,
            )
        )
        self._cv.notify_all()

    def _reset(self, target, state, at):
        # Any running inference carries the old generation. It may finish but
        # cannot enter the new output queue or contribute to its crossfade.
        self._generation += 1
        self._target, self._state = target, state
        self._epoch = at
        self._streak = 0
        self._jobs.clear()
        self._output.clear()
        self._lips.clear()
        if self._origin is not None:
            if self._read is None:
                self._read = max(at, self._origin)
            self._cursor = max(at, self._origin, self._read)
        self._cv.notify_all()

    def _selection_time(self):
        # Delayed resampling taps must not carry pre-switch audio into a fresh target.
        if self._resampler is not None:
            self._resampler = None
            self._end = round(self._source_end * SR)
            self._audio = np.empty(0, "f")
        return (
            self._video_time if self._end is None else max(self._end, self._video_time)
        )

    def select_face(self, face_id):
        with self._cv:
            self._check()
            if type(face_id) is not int or face_id not in self._visible:
                raise ValueError("Face is not visible")
            if self._target != face_id:
                at = self._selection_time()
                self._reset(face_id, "tracking", at)
                self._lips.append((self._video_time, self._visible[face_id]))
            return self._generation

    def clear_selection(self):
        with self._cv:
            self._check()
            if self._target is not None:
                self._reset(
                    None,
                    "unselected",
                    self._selection_time(),
                )
            return self._generation

    def append_video(self, frame, create_time=None):
        stamp = round(_now(create_time) * SR)
        image = _bgr(frame)
        with self._video_lock:
            with self._cv:
                self._check()
                if self._video_time is not None and stamp <= self._video_time:
                    raise ValueError("Video timestamps must increase")
            self._frame += 1
            tracks = self._tracker.tracks
            for key in list(tracks):
                if stamp - tracks[key].last.sample > 60 * SR:
                    del tracks[key]
            self._tracker.update(image, self._frame, stamp, stamp + 640)
            faces, visible = {}, {}
            for key, t in tracks.items():
                pt = t.last
                if pt.frame != self._frame:
                    continue
                t.segments = [[pt]]
                faces[key] = LiveFace(key, pt.box, stamp / SR, t.thumbnail.copy())
                visible[key] = crop(image, pt.roi)
            with self._cv:
                self._check()
                self._video_time = stamp
                # Audio can advance during detection. Only publish fresh observations.
                if self._end is not None and self._end - stamp > GAP:
                    self._streak = 0
                    return []
                self._faces, self._visible = faces, visible
                if self._target is not None:
                    if self._state == "tracking" and stamp - self._lips[-1][0] > GAP:
                        self._reset(self._target, "lost", stamp)
                    if self._target in visible:
                        if self._state == "lost":
                            if (
                                self._last_confirmation is None
                                or stamp - self._last_confirmation > GAP
                            ):
                                self._streak = 0
                            self._last_confirmation = stamp
                            self._streak += 1
                            if self._streak >= 3:
                                self._reset(self._target, "tracking", stamp)
                        if self._state == "tracking":
                            self._lips.append((stamp, visible[self._target]))
                            while stamp - self._lips[0][0] > 3 * SR:
                                self._lips.popleft()
                    else:
                        self._streak = 0
                self._schedule()
                return list(faces.values())

    def _push(self, x):
        self._audio = np.concatenate((self._audio, x))[-3 * SR :]
        self._end += len(x)
        if self._state == "tracking" and self._end - self._lips[-1][0] > GAP:
            self._reset(self._target, "lost", self._end)
        if self._video_time is not None and self._end - self._video_time > GAP:
            self._faces.clear()
            self._visible.clear()
        self._schedule()

    def append_audio(self, frame, create_time=None, *, sample_rate=SR):
        """Timestamp is the exclusive end of the packet on the video clock."""
        end = _now(create_time)
        if hasattr(frame, "mono_samples"):
            sample_rate = frame.sample_rate
            frame = frame.mono_samples()
        if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
            raise ValueError("Invalid sample rate")
        x = _mono(frame)
        start = end - len(x) / sample_rate
        tick = round(start * SR)
        with self._cv:
            self._check()
            if self._rate is not None and self._rate != sample_rate:
                raise ValueError("Sample rate changed during stream")
            if create_time is None and self._source_end is not None:
                # Arrival jitter is not a sampling clock. Without explicit
                # timestamps, adjacent PCM packets are assumed continuous.
                start = self._source_end
                end = start + len(x) / sample_rate
                tick = round(start * SR)
            if self._origin is None:
                self._origin = self._end = tick
                self._rate = sample_rate
                if self._epoch is not None:
                    self._read = self._cursor = max(tick, self._epoch)
            elif start < self._source_end - 0.005:
                raise ValueError("Overlapping audio timestamps")
            elif start > self._source_end + 0.005:
                self._audio = np.empty(0, "f")
                self._resampler = None
                self._end = tick
                if self._epoch is not None:
                    last = self._lips[-1] if self._lips else None
                    self._reset(self._target, self._state, tick)
                    if last:
                        self._lips.append(last)
            self._source_end = (
                end
                if self._source_end is None or start > self._source_end + 0.005
                else self._source_end + len(x) / sample_rate
            )
            if sample_rate == SR:
                self._push(x)
            else:
                if self._resampler is None:
                    self._resampler = av.AudioResampler(
                        format="flt", layout="mono", rate=SR
                    )
                self._last_sample = x[-1]
                packet = av.AudioFrame.from_ndarray(
                    np.ascontiguousarray(x[None]), format="flt", layout="mono"
                )
                packet.sample_rate = sample_rate
                for part in self._resampler.resample(packet):
                    self._push(part.to_ndarray().ravel())

    def _schedule(self, flush=False):
        if self._cursor is None:
            return
        while self._cursor < self._end:
            pos = self._cursor
            n = min(HOP, self._end - pos)
            if self._state != "tracking":
                if n < HOP and not flush:
                    return
                self._put(pos, np.zeros(n, "f"), self._state)
            else:
                if not flush and self._end - pos < HOP + GUARD:
                    return
                base = pos - LEFT
                lo = max(base, self._origin, self._epoch)
                hi = min(pos + HOP + GUARD, self._end)
                first = self._end - len(self._audio)
                if lo < first or lo < self._lips[0][0] - GAP:
                    self._stats["skipped_windows"] += 1
                    self._cursor += n
                    continue
                audio = np.zeros(32000, "f")
                audio[lo - base : hi - base] = self._audio[lo - first : hi - first]
                times = np.array([t for t, _ in self._lips])
                ids = nearest_indices(times, base)
                lips = np.stack([self._lips[i][1] for i in ids])
                if flush:
                    self._cv.wait_for(
                        lambda: (
                            len(self._jobs) < self._jobs.maxlen
                            or self._error
                            or self._closed
                        )
                    )
                    if self._error or self._closed:
                        return
                job = _Window(self._generation, pos, n, audio, lips)
                # The new prediction also covers the previous hop. If that hop
                # has not started yet, serve both from this single inference.
                # Preserve 920 ms of left context and the full right guard.
                if (
                    not flush
                    and self._jobs
                    and self._jobs[-1].count == HOP
                    and self._jobs[-1].start + HOP == pos
                ):
                    job.start = self._jobs.pop().start
                    job.count += HOP
                    self._stats["merged_windows"] += 1
                elif len(self._jobs) == self._jobs.maxlen:
                    self._stats["skipped_windows"] += self._jobs[0].count // HOP
                self._jobs.append(job)
                self._cv.notify_all()
            self._cursor += n

    def _worker(self):
        future = None
        previous = None
        ramp = np.linspace(0, 1, FADE, dtype="f")
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._jobs)
                if self._closed:
                    return
                job = self._jobs.popleft()
                self._busy = True
                self._cv.notify_all()
            try:
                then = time.monotonic()
                pred = self._model.infer(job.audio, job.lips)
                elapsed = (time.monotonic() - then) * 1000
                width = 2 * HOP if job.count > HOP else HOP
                chunk = pred[LEFT + HOP - width : LEFT + HOP].copy()
                if previous == (job.generation, job.start):
                    chunk[:FADE] = future * (1 - ramp) + chunk[:FADE] * ramp
                future = pred[LEFT + HOP : LEFT + HOP + FADE].copy()
                previous = (job.generation, job.start + width)
                with self._cv:
                    self._durations.append(elapsed)
                    self._stats["inferences"] += 1
                    self._stats["last_inference_ms"] = elapsed
                    if job.generation == self._generation and not self._closed:
                        for i in range(0, job.count, HOP):
                            self._put(
                                job.start + i, chunk[i : min(i + HOP, job.count)], "ok"
                            )
                    else:
                        self._stats["stale_results"] += 1
            except Exception as exc:  # noqa: BLE001 - relay worker failures to the consumer
                with self._cv:
                    self._error = exc
                    self._jobs.clear()
                return
            finally:
                with self._cv:
                    self._busy = False
                    self._cv.notify_all()

    def read_audio(self, timeout=None):
        with self._cv:
            ready = self._cv.wait_for(
                lambda: self._output or self._error or self._closed or self._drained,
                timeout,
            )
            if self._error is not None:
                raise RuntimeError("Falcon inference failed") from self._error
            if not ready or self._closed or self._read is None:
                return None
            limit = (
                self._origin + self._output[0].start_sample
                if self._output
                else self._end
            )
            if limit > self._read:
                # Fill discarded work lazily so even long stalls use bounded space.
                chunk = AudioChunk(
                    np.zeros(min(HOP, limit - self._read), "f"),
                    self._read - self._origin,
                    self._target,
                    self._generation,
                    "gap",
                    self.session_id,
                )
            elif self._output:
                chunk = self._output.popleft()
            else:
                return None
            self._read += len(chunk.pcm)
            return chunk

    def flush(self):
        with self._cv:
            self._check()
            if self._resampler is not None:
                # Extend the last sample through the FIR for tiny packets too. The resampler may
                # emit zero samples on a regular drain for short input.
                remaining = round(self._source_end * SR) - self._end
                if remaining > 0:
                    padding = av.AudioFrame.from_ndarray(
                        np.full((1, 1024), self._last_sample, "f"),
                        format="flt",
                        layout="mono",
                    )
                    padding.sample_rate = self._rate
                    tail = np.concatenate(
                        [
                            p.to_ndarray().ravel()
                            for p in self._resampler.resample(padding)
                        ]
                    )
                    self._push(tail[:remaining])
                self._resampler = None
            self._finished = True
            self._schedule(flush=True)
            self._cv.wait_for(
                lambda: (
                    self._closed or self._error or (not self._busy and not self._jobs)
                )
            )
            self._drained = True
            self._cv.notify_all()
            if self._error:
                raise RuntimeError("Falcon inference failed") from self._error

    def close(self):
        with self._cv:
            self._closed = True
            self._jobs.clear()
            self._output.clear()
            self._faces.clear()
            self._visible.clear()
            self._lips.clear()
            self._audio = np.empty(0, "f")
            self._resampler = None
            self._cv.notify_all()
        self._thread.join()
        with self._video_lock:
            self._tracker = None
