"""Restricted reader for the pinned Falcon Small archive only."""

import hashlib
import io
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "weights"
REVISION = "e50af93425c65dfabf15a7f6ea62991c5b632838"
SHA = "a1888b5a3484a38a68c42d1a0e73334b1f2e7924c6e6444b2cfdd27becce928c"


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): "<f4",
            ("torch", "LongStorage"): "<i8",
            ("torch._utils", "_rebuild_tensor_v2"): self.tensor,
        }
        return allowed[module, name]

    def persistent_load(self, key):
        tag, dtype, index, _, size = key
        if tag != "storage" or not index.isdigit():
            raise ValueError(key)
        raw = self.archive.read("falcon/data/" + index)
        a = np.frombuffer(raw, dtype)
        if a.size != size:
            raise ValueError(index)
        return a

    def tensor(self, a, offset, shape, stride, *_):
        if offset != 0 or np.prod(shape) != a.size:
            raise ValueError(shape)
        x = a.reshape(shape)
        if any(
            n > 1 and st != s * a.itemsize
            for n, st, s in zip(shape, x.strides, stride, strict=True)
        ):
            raise ValueError(stride)
        return x


def load():
    raw = (WEIGHTS / "falcon.pt").read_bytes()
    if digest(raw) != SHA:
        raise ValueError("Unknown Falcon checkpoint SHA-256")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if z.read("falcon/byteorder") != b"little":
            raise ValueError("byteorder")
        reader = Reader(io.BytesIO(z.read("falcon/data.pkl")))
        reader.archive = z
        return reader.load()["state_dict"]
