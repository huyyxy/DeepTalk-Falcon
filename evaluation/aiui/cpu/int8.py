"""Quantize only the existing spatial visual graph, in a disposable directory."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import bench
import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)


class Calibration(CalibrationDataReader):
    def __init__(self, tracks):
        self.rows = iter(self.samples(tracks))

    @staticmethod
    def samples(tracks):
        for track in tracks:
            for i in (0, 50, 150, 200):
                x = bench.preprocess(track[i : i + 50])[0, 0]
                seq = np.pad(x, ((2, 2), (0, 0), (0, 0)))
                yield {"mouth": np.stack([seq[j : j + 50] for j in range(5)], axis=1)}

    def get_next(self):
        return next(self.rows, None)


def compare(folder):
    original = bench.root / "web/dist/models/falcon_visual.onnx"
    q = folder / "vision.onnx"
    quantize_static(
        original,
        q,
        Calibration(bench.fixture(Path(".validation"))[1]),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv"],
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    base = bench.session(str(original))
    compressed = bench.session(str(q))
    sep = bench.session("weights/falcon_separator.onnx")
    print(
        "offset face mode bytes visual50 total50 total95 ratio corr gain cover false",
        file=sys.stderr,
    )
    for offset in (40, 80):
        mix, lips, refs = bench.fixture(bench.root / str(offset))
        for j in (0, 1):
            cases = [("fp32", original, base), ("int8", q, compressed)]
            for name, path, engine in cases[:: 1 if j == 0 else -1]:
                bench.spatial = engine
                y, times = bench.run(mix, lips[j], 50, 10, True, sep)
                print(
                    offset,
                    j + 1,
                    name,
                    path.stat().st_size,
                    *(
                        f"{x:.1f}"
                        for x in (
                            np.median(times[:, 1]),
                            np.median(times[:, 3]),
                            np.percentile(times[:, 3], 95),
                        )
                    ),
                    *bench.score(y, refs[:: 1 if j == 0 else -1]),
                    file=sys.stderr,
                    flush=True,
                )


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        compare(Path(directory))
