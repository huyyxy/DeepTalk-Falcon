"""Download the optional reference fixtures from the public Falcon project page."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

BASE = "https://oss.cslikai.cn/demos/small/"
YUNET = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
FILES = {
    "base.wav": "7872eda39979a58517d11e23f607a641790a1e6a327793d55d659aa801e34e76",
    "falcon.wav": "221286e8f02c8a4adf3571f4e63b4cd20127d28c56ea8e2eacff622eb117cdae",
    "s1.mp4": "e2d240eb85d09059cdbb921bdf6d340c3ab24dfdda4cfd1592cd86a1adf1703b",
    "yunet.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
}

if __name__ == "__main__":
    root = Path(".validation")
    root.mkdir(exist_ok=True)
    for name, sha in FILES.items():
        path = root / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(
                YUNET if name == "yunet.onnx" else BASE + name, timeout=150
            ) as r:
                data = r.read(80000000)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Hash mismatch: {name}")
        if not path.exists():
            path.write_bytes(data)
