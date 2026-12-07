"""Download the pinned Falcon ONNX models and InspireFace resource using only the standard library."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
REVISION = "e203d350643f85a16ef2ae99678e27e882068be5"
BASE = f"https://huggingface.co/huyyxy/DeepTalk-Falcon/resolve/{REVISION}/v0.0.1"


def download(name, expected):
    dest = WEIGHTS / name
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
        print(f"Verified {name}")
        return
    print(f"Downloading {name}", flush=True)
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=WEIGHTS, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with urlopen(f"{BASE}/{name}", timeout=120) as response, path.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        path.replace(dest)
        print(f"Installed {name}")
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    manifest = json.loads((WEIGHTS / "manifest.json").read_text(encoding="utf-8"))
    for model in [*manifest["models"], manifest["face"]]:
        download(model["file"], model["sha256"])
