"""Get the pinned InspireFace resource used by DeepTalk-ASD."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

URL = "https://huggingface.co/huyyxy/DeepTalk-ASD/resolve/d503621d075b63d9fa8cc5d4a3ba59ce51bd7905/v0.3.0/Pikachu"
SHA = "5037ba1f49905b783a1c973d5d58b834a645922cc2814c8e3ca630a38dc24431"
if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "weights" / "Pikachu"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=120) as r:
            data = r.read(32 * 1024 * 1024)
    if sha256(data).hexdigest() != SHA:
        raise ValueError(f"Unexpected resource hash for {path}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(data)
    print(path)
