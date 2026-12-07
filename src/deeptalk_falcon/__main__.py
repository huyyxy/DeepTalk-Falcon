import argparse
import json
from pathlib import Path

import cv2

from .offline import FalconExtractorFactory


def main():
    cli = argparse.ArgumentParser(
        description="Index faces and export selected speakers from a video"
    )
    cli.add_argument("input", type=Path)
    cli.add_argument("--out", type=Path, default=Path("output"))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--face-id", type=int, action="append")
    group.add_argument("--all", action="store_true")
    group.add_argument(
        "--choose", action="store_true", help="Choose an ID after previewing thumbnails"
    )
    cli.add_argument("--overwrite", action="store_true")
    cli.add_argument("--model-dir", type=Path)
    args = cli.parse_args()
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)
    with (
        FalconExtractorFactory(model_dir=args.model_dir)
        .create()
        .open_file(args.input) as video
    ):
        faces = video.list_faces()
        rows = []
        ids = [f.id for f in faces] if args.all else args.face_id or []
        ids = list(dict.fromkeys(ids))
        if not set(ids) <= {f.id for f in faces}:
            cli.error("Unknown face ID")
        for f in faces:
            rows.append(
                {
                    "id": f.id,
                    "box": f.box,
                    "intervals": f.intervals,
                    "thumbnail": f"face_{f.id}.jpg",
                }
            )
        files = [
            dest / "faces.json",
            *[dest / r["thumbnail"] for r in rows],
            *[dest / f"speaker_{k}.wav" for k in ids],
        ]
        for p in files:
            if p.resolve() == args.input.resolve() or p.is_symlink():
                cli.error(f"Unsafe output path: {p}")
            if p.exists() and not args.overwrite:
                cli.error(
                    f"Output exists: {p}. Choose another directory or --overwrite."
                )
        for f, r in zip(faces, rows):
            if not cv2.imwrite(str(dest / r["thumbnail"]), f.thumbnail):
                raise OSError(r["thumbnail"])
            print(f"#{f.id}", f.intervals)
        files[0].write_text(json.dumps(rows, indent=2) + "\n")
        if not faces:
            print("No visible faces with usable landmarks.")
        if faces and args.choose:
            print("Preview thumbnails in", dest.resolve())
            choice = input("Face ID (empty to cancel) > ").strip()
            if not choice:
                return
            if choice not in {str(f.id) for f in faces}:
                cli.error("Unknown face ID")
            ids = [int(choice)]
        for k in ids:
            video.select_face(k)
            print(video.export_wav(dest / f"speaker_{k}.wav", overwrite=args.overwrite))


if __name__ == "__main__":
    main()
