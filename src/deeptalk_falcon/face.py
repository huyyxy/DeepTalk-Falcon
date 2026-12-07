"""Per-file identities and compact, timestamped mouth geometry."""

from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

SR = 16000
GAP = round(0.12 * SR)


@dataclass(frozen=True)
class FaceInfo:
    id: int
    intervals: tuple[tuple[float, float], ...]
    thumbnail: np.ndarray = field(repr=False, compare=False)  # BGR
    box: tuple[int, int, int, int]  # first frame x1,y1,x2,y2


@dataclass(frozen=True)
class Point:
    frame: int
    sample: int
    end: int
    roi: tuple[float, float, float]
    box: tuple[int, int, int, int]


@dataclass
class Track:
    id: int
    native: int
    feature: np.ndarray
    segments: list = field(default_factory=list)
    best: float = -1
    thumbnail: np.ndarray | None = None

    @property
    def last(self):
        return self.segments[-1][-1]

    def append(self, image, point, native, quality):
        if (
            not self.segments
            or point.sample - self.last.sample > GAP
            or native != self.native
        ):
            self.segments.append([])
        else:
            prev = self.last
            dt = (point.sample - prev.sample) / SR
            alpha = 1 - np.exp(-dt / np.array([0.065, 0.065, 0.22]))
            roi = np.array(prev.roi) + alpha * (np.array(point.roi) - prev.roi)
            point = Point(point.frame, point.sample, point.end, tuple(roi), point.box)
        self.segments[-1].append(point)
        self.native = native
        if quality > self.best:
            x, y, r, b = point.box
            self.thumbnail = cv2.resize(
                image[y:b, x:r], (112, 112), interpolation=cv2.INTER_AREA
            )
            self.best = quality

    def info(self):
        return FaceInfo(
            self.id,
            tuple((s[0].sample / SR, s[-1].end / SR) for s in self.segments),
            self.thumbnail.copy(),
            self.segments[0][0].box,
        )


@lru_cache(maxsize=1)
def launch(path):
    import inspireface as sdk

    if not path.is_file():
        raise FileNotFoundError(f"Missing InspireFace resource: {path}")
    sdk.launch(resource_path=str(path))
    return sdk


class Tracker:
    def __init__(self, resource):
        sdk = launch(resource.resolve())
        self.session = sdk.InspireFaceSession(
            sdk.HF_ENABLE_FACE_RECOGNITION,
            sdk.HF_DETECT_MODE_LIGHT_TRACK,
            max_detect_num=16,
            auto_launch=False,
        )
        self.session.set_track_model_detect_interval(3)
        self.tracks = {}
        self._next_id = 1

    def update(self, image, frame, start, end):
        h, w = image.shape[:2]
        rows = []
        for face in self.session.face_detection(image):
            x, y, r, b = map(int, face.location)
            box = max(x, 0), max(y, 0), min(w, r), min(h, b)
            if box[2] - box[0] < 24 or box[3] - box[1] < 24:
                continue
            # LIGHT_TRACK may extrapolate a box for one frame over a blank cut.
            x0, y0, x1, y1 = box
            if cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).std() < 3:
                continue
            pts = self.session.get_face_five_key_points(face)
            if pts is None or np.shape(pts) != (5, 2) or not np.isfinite(pts).all():
                continue
            left, right = pts[3:5]
            cx, cy = (left + right) * 0.5
            width = np.linalg.norm(left - right)
            if not (x0 < cx < x1 and y0 < cy < y1 and 5 < width < 0.85 * (r - x)):
                continue
            side = np.clip(2.13 * width, 0.5 * (r - x), 1.1 * (r - x))
            f = self.session.face_feature_extract(image, face)
            if f is None or not np.isfinite(f).all() or np.linalg.norm(f) < 1e-6:
                continue
            f = f / np.linalg.norm(f)
            pt = Point(frame, start, end, (cx, cy, side), box)
            rows.append((pt, int(face.track_id), f))
        # A native track alone cannot transfer an identity to a different face.
        candidates = []
        for i, (pt, native, f) in enumerate(rows):
            matches = []
            for tid, t in self.tracks.items():
                continuous = t.native == native and start - t.last.sample <= GAP
                score = float(t.feature @ f)
                if score >= (0.4 if continuous else 0.55):
                    matches.append((score + (0.08 if continuous else 0), tid))
            matches.sort(reverse=True)
            if matches and (len(matches) == 1 or matches[0][0] - matches[1][0] > 0.04):
                candidates.append((*matches[0], i))
        used = set()
        assigned = {}
        for _, tid, i in sorted(candidates, reverse=True):
            if tid not in used:
                assigned[i] = tid
                used.add(tid)
        for i, (pt, native, f) in enumerate(rows):
            if i in assigned:
                t = self.tracks[assigned[i]]
                t.feature = 0.95 * t.feature + 0.05 * f
                t.feature /= np.linalg.norm(t.feature)
            else:
                tid = self._next_id
                self._next_id += 1
                t = self.tracks[tid] = Track(tid, native, f)
            quality = pt.roi[2] * float(t.feature @ f)
            t.append(image, pt, native, quality)


def crop(image, roi):
    x, y, size = roi
    # Sample directly into the 96px crop even near the image edge.
    scale = size / 96
    transform = np.float32([[scale, 0, x - 47.5 * scale], [0, scale, y - 47.5 * scale]])
    return cv2.cvtColor(
        cv2.warpAffine(
            image,
            transform,
            (96, 96),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        ),
        cv2.COLOR_BGR2GRAY,
    )
