"""PTS-based decoding and bounded-window Falcon extraction."""

import av
import numpy as np

from .face import GAP, SR, crop

HOP, LEFT, GUARD, FADE = 8000, 22720, 1280, 320


def audio_file(path, pcm):
    with av.open(str(path)) as c:
        if not c.streams.audio:
            raise ValueError("Video has no audio track")
        if not c.streams.video:
            raise ValueError("Input has no video track")
        stream = c.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        origin = None
        written = 0

        def packets():
            for frame in c.decode(stream):
                yield from resampler.resample(frame)
            yield from resampler.resample(None)

        for frame in packets():
            pos = (
                round(frame.pts * frame.time_base * SR)
                if frame.pts is not None
                else (origin or 0) + written
            )
            if origin is None:
                origin = pos
            delta = pos - origin - written
            if abs(delta) <= max(1, round(stream.time_base * SR)):
                delta = 0
            if delta > 0:
                if delta > SR * 3600:
                    raise ValueError("Invalid audio timestamp gap")
                pcm.seek(delta * 4, 1)
                written += delta
            samples = frame.to_ndarray().ravel()[max(0, -delta) :]
            pcm.write(samples.tobytes())
            written += len(samples)
        if not written:
            raise ValueError("Empty audio stream")
        if stream.duration is not None:
            duration = round(stream.duration * stream.time_base * SR)
            if 0 <= written - duration < 2048 and duration > 0:
                written = duration
        pcm.flush()
        return origin, written


def image_of(frame):
    image = frame.to_ndarray(format="bgr24")
    return np.ascontiguousarray(np.rot90(image, round(frame.rotation / 90)))


def video_frames(path, origin, length):
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        period = SR / float(stream.average_rate or 25)
        previous = None
        for i, frame in enumerate(c.decode(stream)):
            pos = (
                round(frame.pts * frame.time_base * SR) - origin
                if frame.pts is not None
                else round(i * period) - origin
            )
            if previous is not None:
                j, start, prev = previous
                if pos <= start:
                    continue
                if min(pos, start + GAP) > max(0, start) and start < length:
                    yield j, max(0, start), min(length, pos, start + GAP), prev
            if pos >= length:
                return
            previous = (i, pos, frame)
        if previous is not None:
            j, start, prev = previous
            duration = (
                round(prev.duration * prev.time_base * SR)
                if prev.duration
                else round(period)
            )
            end = min(length, start + min(GAP, max(1, duration)))
            if end > max(start, 0):
                yield j, max(0, start), end, prev


def nearest_indices(times, base):
    centers = base + np.arange(50) * 640 + 320
    right = np.minimum(np.searchsorted(times, centers), len(times) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(
        abs(times[left] - centers) <= abs(times[right] - centers), left, right
    )
    return indices


def windows(model, pcm, segment, frames):
    start, end = segment[0].sample, segment[-1].end
    times = np.array([pt.sample for pt in segment])
    cache = {}
    next_index = 0
    future = None
    ramp = np.arange(FADE, dtype="f") / (FADE - 1)
    for offset in range(start, end, HOP):
        base = offset - LEFT
        lo, hi = max(base, start), min(end, offset + HOP + GUARD)
        audio = np.zeros(32000, "f")
        pcm.seek(lo * 4)
        audio[lo - base : hi - base] = np.frombuffer(pcm.read((hi - lo) * 4), dtype="f")
        indices = nearest_indices(times, base)
        for key in list(cache):
            if key < indices[0]:
                del cache[key]
        # A 500 ms hop shifts the 25 Hz sampling grid by half a frame.
        # Preserve intervening source frames for later windows, including VFR.
        for k in range(max(next_index, indices[0]), indices[-1] + 1):
            pt = segment[k]
            for j, ts, _, frame in frames:
                if j >= pt.frame:
                    break
            else:
                raise ValueError("Video ended before indexed frame")
            if j != pt.frame or ts != pt.sample:
                raise ValueError("Video index changed")
            cache[k] = crop(image_of(frame), pt.roi)
        next_index = indices[-1] + 1
        pred = model.infer(audio, np.stack([cache[k] for k in indices]))
        chunk = pred[LEFT : LEFT + HOP].copy()
        if future is not None:
            chunk[:FADE] = future * (1 - ramp) + chunk[:FADE] * ramp
        future = pred[LEFT + HOP : LEFT + HOP + FADE].copy()
        yield chunk[: end - offset]
