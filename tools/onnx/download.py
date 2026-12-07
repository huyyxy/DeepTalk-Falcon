"""Fetch the pinned Falcon Small archive. Never overwrite a different file."""

from urllib.request import urlopen

from checkpoint import REVISION, SHA, WEIGHTS, digest


def main():
    WEIGHTS.mkdir(exist_ok=True)
    path = WEIGHTS / "falcon.pt"
    if path.exists():
        if digest(path.read_bytes()) != SHA:
            raise ValueError(f"Unexpected hash: {path}")
        return
    with urlopen(
        f"https://huggingface.co/JusperLee/Falcon/resolve/{REVISION}/falcon.pt",
        timeout=120,
    ) as response:
        data = response.read(47156344)
    if digest(data) != SHA:
        raise ValueError("Checkpoint hash mismatch")
    with path.open("xb") as f:
        f.write(data)


if __name__ == "__main__":
    main()
