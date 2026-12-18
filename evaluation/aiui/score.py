"""Score saved predictions and monitor logs. Supply run.sh's fresh directory."""

import json
import sys
import wave
from pathlib import Path

import numpy as np
from scipy.io.wavfile import read

OUT = Path(sys.argv[1])
KEEP = np.r_[:68, 150:218]
MODES = ("single", "dual", "energy", "motion")


def active(x):
    return np.mean(x**2, axis=-1) > 1e-5


def decibels(x):
    return 20 * np.log10(abs(x))


def auc(pos, score):
    delta = score[pos, None] - score[~pos]
    return (np.sign(delta).mean() + 1) / 2


def reference(path):
    sr, data = read(path)
    assert sr == 16000 and data.dtype == np.float32
    return data[: 256 * 640].astype(float).reshape(-1, 640)[KEEP]


def verify_pcm(y, face, mode):
    # Match quality.mjs' PCM16 quantizer. Allow small cross-run GPU differences.
    path = OUT / ".validation/web" / f"live-{face}-{mode}.wav"
    with wave.open(str(path)) as fp:
        assert fp.getframerate() == 16000 and fp.getnframes() == 256 * 640
        original = np.frombuffer(fp.readframes(256 * 640), "<i2").reshape(-1, 640)
    error = np.max(np.abs(original[KEEP] - y))
    assert error <= 2, f"quality.mjs mismatch: {error} PCM units"
    return int(error)


def gate(y, roll):
    """Two frames to open / close. Apply 5 ms fades only within a sent span."""
    out = np.zeros_like(y)
    for start in (0, 68):
        frames = y[start : start + 68]
        send = np.zeros(68, bool)
        opened = False
        previous = None
        for i, on in enumerate(active(frames)):
            send[i] = opened
            if previous == on and opened != on:
                opened = on
                if opened and roll:
                    send[i - 1 : i + 1] = True
            previous = on
        dst = out[start : start + 68]
        dst[send] = frames[send]
        ramp = np.linspace(0, 1, 80)
        dst[send & ~np.r_[False, send[:-1]], :80] *= ramp
        dst[send & ~np.r_[send[1:], False], -80:] *= ramp[::-1]
    return out


def onset_coverage(pos, y):
    # Count the first two active frames after >= 80 ms quiet, within each span.
    mask = np.zeros_like(pos)
    for start in (0, 68):
        for i in range(start + 2, start + 67):
            if not pos[i - 2 : i].any() and pos[i : i + 2].all():
                mask[i : i + 2] = True
    return f"{(mask & active(y)).sum()}/{mask.sum()}"


def signal(offset):
    folder = OUT / str(offset) if offset else OUT
    refs = folder if offset else Path(".validation")
    sources = [reference(refs / f"{name}.wav") for name in ("falcon", "medium-falcon")]
    trace = json.loads((folder / "trace.json").read_text())
    for case in dict.fromkeys(w["condition"] for w in trace):
        for face in (1, 2):
            t, b = sources[face - 1], sources[2 - face]
            rows = [w for w in trace if w["condition"] == case and w["id"] == face]
            assert len(rows) == 8
            delta = (
                np.concatenate([w["delta"] for w in rows])
                .reshape(2, 88)[:, :68]
                .ravel()
            )
            silent = case in ("muted", "still")
            pos = active(t) & (not silent)
            overlap, alone = pos & active(b), ~pos & active(b)
            modes = list(enumerate(MODES))
            if case == "base":
                modes.extend([(1, "gate"), (1, "gate_roll")])
            for m, mode in modes:
                path = folder / f"{case}-{face}-{MODES[m]}.f32"
                raw = np.fromfile(path, "<f4").reshape(256, 640)[KEEP]
                assert np.all(np.isfinite(raw))
                q = np.floor(np.clip(raw.astype(float), -1, 1) * 32767 + 0.5)
                check = not offset and case == "base" and mode in ("single", "dual")
                diff = verify_pcm(q, face, m) if check else "-"
                y = q / 32768
                if mode.startswith("gate"):
                    y = gate(y, mode == "gate_roll")
                passes = sum(w["use"][m] for w in rows)
                hit = (active(y) & pos).sum()
                fp = (active(y) & alone).sum()
                leak = decibels(np.linalg.norm(y[alone]) / np.linalg.norm(b[alone]))
                quality = ["-"] * 6
                if overlap.any():
                    a, u, v = [x[overlap].ravel() for x in (t, b, y)]
                    (gain, other), _, rank, _ = np.linalg.lstsq(
                        np.stack((a, u), 1), v, rcond=None
                    )
                    assert rank == 2
                    correlation = (v @ a) / np.linalg.norm(v) / np.linalg.norm(a)
                    ratio = decibels(other / gain)
                    relative = decibels(np.linalg.norm(a) / np.linalg.norm(u))
                    quality = [
                        f"{relative:.2f}",
                        f"{ratio:.2f}",
                        f"{correlation:.4f}",
                        f"{gain:.4f}",
                        f"{auc(pos, delta):.3f}",
                        f"{auc(pos, np.mean(y**2, axis=1)):.3f}",
                    ]
                yield (
                    offset,
                    case,
                    face,
                    mode,
                    sum(w["gpu"] for w in rows),
                    passes,
                    overlap.sum(),
                    *quality,
                    f"{hit}/{pos.sum()}",
                    f"{fp}/{alone.sum()}",
                    f"{leak:.2f}",
                    onset_coverage(pos, y),
                    diff,
                )


def monitoring():
    for side in ("left", "right"):
        for clip in ("continuous", "cuts"):
            for mode in ("normal", "dual"):
                data = json.loads((OUT / f"{side}-{clip}-{mode}.json").read_text())
                blocks = data["blocks"]
                assert all(b["ms"] > 0 and b["delay"] > 0 for b in blocks)
                ms = np.array([b["ms"] for b in blocks])
                # Use scheduled block lengths only on the continuous fixture.
                # Stops shorten durations in the cut test, even to zero.
                spans = np.rint([1000 * (b["end"] - b["at"]) for b in blocks])
                hop, rtf = "-", "-"
                if clip == "continuous":
                    hop = ",".join(map(str, np.unique(spans).astype(int)))
                    rtf = f"{ms.sum() / spans.sum():.3f}"
                yield (
                    side,
                    clip,
                    mode,
                    data["backend"],
                    len(blocks),
                    hop,
                    data["delayMedian"],
                    data["delayP95"],
                    data["captureMedian"],
                    data["queueMedian"],
                    data["median"],
                    int(np.quantile(ms, 0.95, method="inverted_cdf")),
                    rtf,
                    f"{data['covered']:.3f}",
                    f"{data['seconds']:.3f}",
                    data["perf"],
                )


def save(name, fields, rows):
    with (OUT / name).open("w") as out:
        print(*fields.split(), sep="\t", file=out)
        for row in rows:
            print(*row, sep="\t", file=out)


save(
    "monitor.tsv",
    "side clip mode backend blocks hop_ms delay50 delay95 capture50 queue50 "
    "infer_upper_median infer95 inference_RTF covered_s elapsed_s last_UI",
    monitoring(),
)
save(
    "signal.tsv",
    "offset_s condition face mode gpu_windows extra_calls overlap_frames "
    "ref_T_over_B_dB ratio_dB cosine gain delta_auc output_energy_auc "
    "target_on bystander_only_on residual_dB onset_on pcm_max_error",
    (row for offset in (0, 40, 80) for row in signal(offset)),
)
