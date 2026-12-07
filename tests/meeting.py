"""Optional evaluation on the public Falcon small meeting demo, first 20 seconds."""

from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile

from deeptalk_falcon import Falcon


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def crops(root):
    det = cv2.FaceDetectorYN.create(str(root / "yunet.onnx"), "", (540, 960), 0.65)
    v = cv2.VideoCapture(str(root / "s1.mp4"))
    frames = []
    roi = None
    for _ in range(500):
        ok, im = v.read()
        if not ok:
            raise ValueError("Short video")
        faces = det.detect(cv2.resize(im, (540, 960)))[1]
        if faces is None:
            raise ValueError("Face lost")
        a, b = faces[0, 10:14].reshape(2, 2)
        new = np.array([*(a + b), faces[0, 2] * 1.65])
        roi = new if roi is None else roi * 0.55 + new * 0.45
        crop = cv2.getRectSubPix(im, (round(roi[2]),) * 2, tuple(roi[:2]))
        frames.append(
            cv2.cvtColor(
                cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
        )
    v.release()
    return np.stack(frames)


def run():
    root = Path(".validation")
    rate, mix = wavfile.read(root / "base.wav")
    sr, ref = wavfile.read(root / "falcon.wav")
    assert rate == sr == 16000
    mix = mix[:320000, 0].astype("f") / 32768
    ref = ref[: len(mix)]
    m = Falcon("weights")
    lips = crops(root)

    def evaluate(frames):
        return np.concatenate(
            [m.infer(x, f) for x, f in zip(np.split(mix, 10), np.split(frames, 10))]
        )

    out = evaluate(lips)
    control = evaluate(np.roll(lips, 250, axis=0))
    print(
        "Pearson correlation to demo output",
        {"mix": corr(mix, ref), "onnx": corr(out, ref), "shifted": corr(control, ref)},
    )
    print("RMS", *[np.sqrt(np.mean(x * x)) for x in (mix, ref, out, control)])
    print(
        "Window correlations",
        [round(corr(x, y), 3) for x, y in zip(np.split(out, 10), np.split(ref, 10))],
    )
    assert corr(out, ref) > max(0.9, corr(mix, ref), corr(control, ref))


if __name__ == "__main__":
    run()
