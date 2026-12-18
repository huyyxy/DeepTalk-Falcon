"""Follow tests/replay.py with a 20 ms polling consumer, without a player."""

import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from deeptalk_falcon import FalconExtractorFactory
from deeptalk_falcon.media import SR, audio_file, image_of, video_frames

PAIR = Path(".validation/pair.mkv")
REPEATS = 5
N = 256 * 640


def replay():
    extractor = FalconExtractorFactory().create()
    events, reads = [], []
    with TemporaryFile() as src, extractor.open_stream() as stream:
        origin, n = audio_file(PAIR, src)
        assert n == N
        src.seek(0)
        audio = np.frombuffer(src.read(n * 4), dtype="f")

        def drain():
            while (chunk := stream.read_audio(timeout=0)) is not None:
                reads.append((time.monotonic() - start, chunk))
                assert chunk.generation == stream.generation

        for cycle in range(REPEATS):
            for i, s, _, frame in video_frames(PAIR, origin, N):
                assert s == i * 640
                pos = cycle * N + s
                image = image_of(frame)
                if pos == 0:
                    start = time.monotonic()
                time.sleep(max(0, start + pos / SR - time.monotonic()))
                faces = stream.append_video(image, create_time=pos / SR)
                if pos == 0:
                    left, right = [f.id for f in sorted(faces, key=lambda f: f.box[0])]
                if i in (0, 200):
                    target = left if i == 0 else right
                    generation = stream.select_face(target)
                    label = "switch_left" if cycle else "initial"
                    if i == 200:
                        label = "switch_right"
                    events.append((label, pos, time.monotonic() - start, generation))
                # Epoch actually changes on confirmation, after the 6.00 s return.
                if (
                    150 <= i < 200
                    and events[-1][0] != "recover_left"
                    and stream.stats["state"] == "tracking"
                ):
                    events.append(
                        (
                            "recover_left",
                            cycle * N + 6 * SR,
                            time.monotonic() - start,
                            stream.generation,
                        )
                    )
                for j in (0, 320):
                    end = (pos + j + 320) / SR
                    time.sleep(max(0, start + end - time.monotonic()))
                    stream.append_audio(audio[s + j : s + j + 320], create_time=end)
                    drain()
        stream.flush()
        drain()
        return events, reads, left, right, time.monotonic() - start, stream.stats


def quantiles(seconds):
    if not seconds:
        return None
    return np.round(1000 * np.percentile(seconds, [50, 95]), 1).tolist()


def active(name):
    buf = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(PAIR.with_name(name)),
            "-t",
            "10.24",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ]
    )
    frames = np.frombuffer(buf, "<f4").reshape(N // 640, 640)
    return np.repeat(np.mean(frames**2, axis=1) > 1e-5, 640)


def report():
    events, reads, left, right, wall, stats = replay()
    # Intersect each status with the source timeline (gaps may span a cut).
    status = np.zeros(N * REPEATS, np.uint8)
    samples = 0
    ok, wrong = [], 0
    for at, block in reads:
        assert block.start_sample == samples
        stop = samples + len(block.pcm)
        status[samples:stop] = {"ok": 1, "gap": 2, "lost": 3}[block.status]
        if block.status == "ok":
            expected = left if samples % N < 8 * SR else right
            wrong += int(block.face_id != expected)
            ok.append((at, block))
        else:
            assert not block.pcm.any()
        samples = stop
    assert samples == N * REPEATS
    status = status.reshape(REPEATS, N)
    assert not np.any(status[:, 4 * SR : 6 * SR] == 1)
    # Eligible sample coverage only. "ok" does not prove intelligibility.
    left_on, right_on = active("falcon.wav"), active("medium-falcon.wav")
    counts, speech = {}, {}
    for name, lo, hi in [
        ("left", 0, 4 * SR),
        ("absent", 4 * SR, 6 * SR),
        ("left_recovered", 6 * SR, 8 * SR),
        ("right", 8 * SR, N),
    ]:
        counts[name] = np.bincount(status[:, lo:hi].ravel(), minlength=4)[1:].tolist()
        if name != "absent":
            mask = right_on if name == "right" else left_on
            selected = status[:, lo:hi][:, mask[lo:hi]]
            speech[name] = [int(np.count_nonzero(selected == 1)), selected.size]

    delays = {}
    for label, total in [
        ("initial", 1),
        ("switch_left", REPEATS - 1),
        ("recover_left", REPEATS),
        ("switch_right", REPEATS),
    ]:
        source, confirmed, intervals, holes = [], [], [], []
        for kind, pos, ready, generation in events:
            if kind != label:
                continue
            for j, (at, block) in enumerate(ok):
                if block.generation != generation:
                    continue
                source.append(at - pos / SR)
                confirmed.append(at - ready)
                if j:
                    prior, last = ok[j - 1]
                    intervals.append(at - prior)
                    holes.append(
                        (block.start_sample - last.start_sample - len(last.pcm)) / SR
                    )
                break
        delays[label] = {
            "expected": total,
            "observed": len(source),
            "event_to_read": quantiles(source),
            "confirmed_to_read": quantiles(confirmed),
            "read_interval": quantiles(intervals),
            "missing_timeline": quantiles(holes),
        }
    return {
        "input_s": samples / SR,
        "wall_s": round(wall, 3),
        "ok_blocks": len(ok),
        "wrong_ok_id": wrong,
        "samples_ok_gap_lost": counts,
        "active_samples_ok_total": speech,
        "block_age_ms_p50_p95": quantiles([t - b.start_sample / SR for t, b in ok]),
        "transitions_ms_p50_p95": delays,
        "stats": stats,
    }


if __name__ == "__main__":
    with open(sys.argv[1], "x") as output:
        json.dump(report(), output, indent=2)
        output.write("\n")
