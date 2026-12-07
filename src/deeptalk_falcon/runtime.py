"""Two-second Falcon Small inference. Requires only NumPy and ONNX Runtime."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

WINDOW = np.hanning(257)[:-1].astype("f")


def spectrum(audio):
    if (
        audio.shape != (32000,)
        or audio.dtype != np.float32
        or not np.isfinite(audio).all()
    ):
        raise ValueError("Expected 32000 finite mono float32 samples at 16 kHz")
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(audio, 128, mode="reflect"), 256
    )[::128]
    z = np.fft.rfft(frames * WINDOW).astype("complex64")
    return np.stack([z.real, z.imag, np.sqrt(np.abs(z) ** 2 + np.finfo("f").eps)])[None]


def inverse(y):
    z = y[0, 0] + 1j * y[0, 1]
    frames = np.fft.irfft(z).astype("f") * WINDOW
    out = np.zeros((len(z) + 1) * 128, "f")
    gain = np.zeros_like(out)
    for i, frame in enumerate(frames):
        loc = slice(i * 128, i * 128 + 256)
        out[loc] += frame
        gain[loc] += WINDOW**2
    result = out[128:32128] / gain[128:32128]
    if result.shape != (32000,) or not np.isfinite(result).all():
        raise RuntimeError("Invalid output")
    return result


def preprocess(mouth):
    if mouth.shape != (50, 96, 96) or mouth.dtype != np.uint8:
        raise ValueError("Expected 50 grayscale uint8 mouth crops at 25 fps, 96x96")
    return ((mouth[:, 4:92, 4:92].astype("f") / 255 - 0.421) / 0.165)[None, None]


class Falcon:
    def __init__(self, directory, threads=4):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        # Leave idle CPU time to face tracking and device callbacks between hops.
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def session(item):
            data = (directory / item["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(item["file"])
            return ort.InferenceSession(
                data, sess_options=opt, providers=["CPUExecutionProvider"]
            )

        self.visual, self.separator = map(session, manifest["models"])

    def infer(self, audio, mouth):
        v = self.visual.run(None, {"mouth": preprocess(mouth)})[0]
        y = self.separator.run(None, {"spectrum": spectrum(audio), "visual": v})[0]
        return inverse(y)
