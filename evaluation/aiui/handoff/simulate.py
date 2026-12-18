"""Synthetic 25 Hz policy test. No audio, models or production code are run.

Each independent case starts with a known owner speaking up to t=0.
An interval is [start, stop) in ms. Observations arrive at frame end.
The scorer knows the intended turn. The controller sees only the current
high-confidence IDs, missing IDs and unknown (occluded) IDs.
"""

from dataclasses import dataclass
from math import ceil

STEP = 40
END = 1200


@dataclass(frozen=True)
class Case:
    name: str
    speech: tuple  # (ID, start, stop) intervals
    initial: str = "A"
    leave: bool = False  # initial owner leaves at t=0
    masked: tuple = ()
    false_high: tuple = ()
    takeover: str = ""  # scoring label only


def cases():
    yield Case("pause", (("B", 0, 320), ("A", 320, END)))
    yield Case("overlap", (("A", 0, END), ("B", 0, 640)))
    yield Case("turn", (("A", 0, END), ("B", 0, 560)), masked=(("A", 0, 560),))
    # C is silent but gets false evidence for a short or a longer interval.
    for width in (80, 200):
        yield Case(f"C{width}", (), leave=True, false_high=(("C", 560, 560 + width),))
    for start in (-200, 0, 240):
        yield Case(f"exit{start}", (("B", start, END),), leave=True, takeover="B")
    for start in (0, 160, 400):
        yield Case(f"wait{start}", (("B", start, END),), takeover="B")
        yield Case(f"back{start}", (("A", start, END),), initial="B", takeover="A")
    yield Case("brief", (("B", 0, 320),), takeover="B")


# (visible silence, absent, continuous unique challenger, pre-roll) in ms.
# Sensitivity probes only, not recommended production settings.
POLICIES = {
    "immediate": (40, 40, 40, 0),
    "split_single": (480, 160, 40, 0),
    "one_timer": (480, 480, 120, 0),
    "split": (480, 160, 120, 0),
    "split_roll": (480, 160, 120, 160),
}


def active(intervals, t):
    return {face for face, start, stop in intervals if start <= t < stop}


def replay(case, policy):
    silence, absence, confirm, roll = policy
    owner = case.initial
    quiet = gone = streak = 0
    previous = None
    sent = {}  # Source tick -> ID. Assume unsent ticks are still recoverable.
    switches = []
    for t in range(0, END, STEP):
        missing = {case.initial} if case.leave else set()
        unknown = active(case.masked, t)
        high = (active(case.speech, t) | active(case.false_high, t)) - unknown - missing
        if owner in high:
            sent[t] = owner
        # Unknown keeps the identity and closes the gate. It cannot count
        # towards visible silence. Only one challenger can accumulate evidence.
        eligible = owner not in high and owner not in unknown
        quiet = quiet + STEP if eligible and owner not in missing else 0
        gone = gone + STEP if owner in missing else 0
        candidate = next(iter(high)) if eligible and len(high) == 1 else None
        streak = (streak if candidate == previous else 0) + STEP if candidate else 0
        previous = candidate
        if streak >= confirm and (quiet >= silence or gone >= absence):
            owner = candidate
            decision = t + STEP
            switches.append((decision, owner))
            # Re-extract only the uncommitted, continuously supported suffix
            # for the new ID. No previous owner's output is ever replayed.
            for tick in range(decision - min(roll, streak), decision, STEP):
                assert tick not in sent
                sent[tick] = owner
            quiet = gone = streak = 0
            previous = None
    return sent, switches


def percentile(values, p):
    # Nearest rank, successful decisions only.
    return sorted(values)[ceil(p * len(values)) - 1] if values else "-"


def score(policy):
    wrong = misses = covered = wanted = false_open = silent = 0
    delays = []
    events = []
    for case in cases():
        sent, switches = replay(case, policy)
        if case.takeover:
            who, start, stop = case.speech[0]
            # For speech already underway, the eligible turn starts at exit.
            assert who == case.takeover
            start = max(0, start)
            hits = [t for t, face in switches if start <= t < stop and face == who]
            if hits:
                delays.append(hits[0] - start)
            else:
                misses += 1
            expected = {t: who for t in range(start, stop, STEP)}
            wrong += sum(
                not (start <= t < stop and face == who) for t, face in switches
            )
        else:
            expected = {
                t: case.initial
                for t in range(0, END, STEP)
                if case.initial in active(case.speech, t)
            }
            wrong += sum(face != case.initial for _, face in switches)
        covered += sum(sent.get(t) == face for t, face in expected.items()) * STEP
        wanted += len(expected) * STEP
        false_open += len(sent.keys() - expected.keys()) * STEP
        silent += END - len(expected) * STEP
        events.append(",".join(f"{face}@{t}" for t, face in switches) or "-")
    return [
        len(delays),
        misses,
        wrong,
        percentile(delays, 0.5),
        percentile(delays, 0.95),
        covered,
        wanted,
        false_open,
        silent,
        *events,
    ]


if __name__ == "__main__":
    print(
        "policy",
        "hits",
        "misses",
        "wrong_switches",
        "p50_ms",
        "p95_ms",
        "covered_ms",
        "wanted_ms",
        "false_open_ms",
        "silent_ms",
        *(case.name for case in cases()),
        sep="\t",
    )
    for name, params in POLICIES.items():
        print(name, *score(params), sep="\t")
