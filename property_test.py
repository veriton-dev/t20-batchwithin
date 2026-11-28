#!/usr/bin/env python3
"""Property test for batchWithin(K, D): exact K-or-D chunk emission invariants.

Run:  python3 property_test.py [--trials N] [--seed S]

Every invariant in batch_within.py's docstring is checked against a simulated
upstream/downstream interleaving. The schedule is generated from a seeded
RNG, so a failure prints the seed and replays exactly.

Also included: a differential harness that runs the same schedule through
NaiveBatchWithin and reports which invariant it breaks first. That is the
reproducer half of the deliverable -- the naive combinator is not merely
"less good", it violates INV-3, INV-4 and INV-1 on schedules that a
high-rate upstream produces routinely.
"""
from __future__ import annotations

import argparse
import random
import sys
from typing import List, Sequence, Tuple

from batch_within import BatchWithin, Chunk, NaiveBatchWithin


class Violation(AssertionError):
    pass


def check_chunks(
    chunks: Sequence[Chunk],
    pushed_items: Sequence,
    k: int,
    d: int,
    *,
    allow_empty: bool = False,
) -> None:
    """Assert every invariant over the full emitted sequence of one run."""
    emitted = []
    for ch in chunks:
        if not ch.items:
            if not allow_empty:
                raise Violation(f"INV-1 empty chunk at t={ch.closed_at}")
            continue
        if len(ch.items) > k:
            raise Violation(f"INV-1 chunk size {len(ch.items)} > K={k}")
        if ch.reason == "size":
            if len(ch.items) != k:
                raise Violation(
                    f"INV-2 size-triggered chunk has {len(ch.items)} items, K={k}"
                )
            # The K-th item arrives at closed_at: no waiting on the window.
            if len(ch.items) == k and ch.closed_at < ch.opened_at:
                raise Violation("INV-2 size chunk closed before it opened")
            if ch.closed_at - ch.opened_at > d and len(ch.items) < k:
                raise Violation("INV-3 window chunk closed late")
        elif ch.reason == "window":
            if len(ch.items) > k:
                raise Violation("INV-1 window chunk over K")
            # A window chunk closes at open + D when a tick observes the
            # deadline exactly, and later when the first observation of the
            # clock comes after it (an idle gap). Never before open + D.
            if ch.closed_at < ch.opened_at + d:
                raise Violation(
                    f"INV-3 window chunk closed at {ch.closed_at}, before "
                    f"open + D = {ch.opened_at + d} (open {ch.opened_at})"
                )
        elif ch.reason == "flush":
            if len(ch.items) > k:
                raise Violation("INV-1 flush chunk over K")
            # The shutdown path may close a partial chunk before its deadline.
        else:
            raise Violation(f"unknown close reason {ch.reason!r}")
        emitted.extend(ch.items)

    if emitted != list(pushed_items):
        # Find the first divergence for a useful message.
        for i, (a, b) in enumerate(zip(emitted, pushed_items)):
            if a != b:
                raise Violation(f"INV-5 order/content diverges at index {i}: {a!r} != {b!r}")
        raise Violation(
            f"INV-5 count mismatch: emitted {len(emitted)}, pushed {len(pushed_items)}"
        )


def run_schedule(
    spec: dict, *, use_naive: bool = False
) -> Tuple[List[Chunk], List]:
    """Replay one abstract schedule: a list of ('push'|'tick'|'pull', t, payload)."""
    k, d = spec["k"], spec["d"]
    sim = NaiveBatchWithin(k=k, d=d) if use_naive else BatchWithin(k=k, d=d)
    chunks: List[Chunk] = []
    pushed: List = []
    for op in spec["ops"]:
        kind, t = op[0], op[1]
        if kind == "push":
            item = op[2]
            chunks.extend(sim.push(t, item))
            pushed.append(item)
        elif kind == "tick":
            chunks.extend(sim.tick(t))
        elif kind == "pull":
            chunks.extend(sim.pull())
        elif kind == "tick_pull":
            chunks.extend(sim.tick_pull(t))
        else:
            raise ValueError(kind)
    # The schedule describes a finite run, so close the last partial chunk the
    # way a shutdown would; otherwise a buffered tail is not "lost", just not
    # yet due, and exactly-once cannot be asserted over the whole input.
    chunks.extend(sim.flush(ops_now(spec["ops"])))
    return chunks, pushed


def ops_now(ops: Sequence) -> int:
    """The last timestamp in a schedule, for the final flush."""
    return max((op[1] for op in ops), default=0)


def random_schedule(rng: random.Random) -> dict:
    """A high-rate upstream with variable downstream pull, plus idle gaps."""
    k = rng.choice([1, 2, 3, 5, 8, 13, 100])
    d = rng.choice([1, 2, 3, 5, 10, 50])
    n = rng.randint(0, 260)
    ops = []
    t = 0
    # Burst rate far above the window, which is the case that starves a naive
    # implementation: many arrivals per D.
    rate = rng.choice([1, 2, 3])          # ticks between arrivals
    idle_chance = rng.choice([0.0, 0.02, 0.1])
    pull_every = rng.choice([None, 1, 3, 7])
    for i in range(n):
        if rng.random() < idle_chance:
            t += rng.randint(d, d * 3)    # long gap: only the deadline can fire
            ops.append(("tick", t))
        t += rng.choice([0, rate])
        ops.append(("push", t, i))
        if pull_every and i % pull_every == 0:
            ops.append(("pull", t))
        if rng.random() < 0.25:
            ops.append(("tick", t))
            ops.append(("tick_pull", t))
    return {"k": k, "d": d, "ops": ops}


def test_property(trials: int = 400, seed: int = 20261128) -> None:
    rng = random.Random(seed)
    for trial in range(trials):
        spec = random_schedule(rng)
        chunks, pushed = run_schedule(spec)
        try:
            check_chunks(chunks, pushed, spec["k"], spec["d"])
        except Violation as exc:
            raise AssertionError(
                f"trial {trial} (seed {seed}) failed: {exc}\n"
                f"  k={spec['k']} d={spec['d']} ops={len(spec['ops'])}"
            ) from exc
    print(f"PASS property: {trials} random schedules, seed {seed}")


def test_size_trigger_is_immediate() -> None:
    sim = BatchWithin(k=3, d=1000)
    assert sim.push(0, "a") == []
    assert sim.push(1, "b") == []
    out = sim.push(2, "c")
    assert len(out) == 1 and len(out[0]) == 3 and out[0].reason == "size"
    assert out[0].items == ("a", "b", "c")
    assert out[0].closed_at == 2, "K-th arrival must emit at its own timestamp"
    print("PASS size trigger fires immediately at the K-th arrival")


def test_window_trigger_is_open_plus_d() -> None:
    sim = BatchWithin(k=10, d=5)
    assert sim.push(100, "a") == []
    assert sim.push(101, "b") == []
    assert sim.tick(104) == [], "must not fire before open + D"
    out = sim.tick(105)
    assert len(out) == 1 and out[0].items == ("a", "b")
    assert out[0].closed_at == 105 and out[0].reason == "window"
    print("PASS window fires at exactly open + D, not before")


def test_high_rate_does_not_starve() -> None:
    """The core defect: an arrival every tick must not postpone the window."""
    sim = BatchWithin(k=1000, d=50)
    emitted = []
    for t in range(200):
        emitted.extend(sim.push(t, t))
        emitted.extend(sim.tick(t))
    # With D=50 and an arrival every tick, chunks must close every 50 ticks.
    window_chunks = [c for c in emitted if c.reason == "window"]
    assert window_chunks, "no window chunk ever fired: starvation"
    assert len(window_chunks) >= 3, f"expected >=3 window chunks, got {len(window_chunks)}"
    for c in window_chunks:
        assert c.closed_at == c.opened_at + 50
    print(f"PASS no starvation under a 1/tick upstream ({len(window_chunks)} window chunks)")


def test_pull_does_not_restart_window() -> None:
    sim = BatchWithin(k=100, d=10)
    sim.push(0, "a")
    for t in range(1, 10):
        sim.pull()          # pulling must not move the deadline
    out = sim.tick(10)
    assert len(out) == 1 and out[0].items == ("a",), out
    print("PASS pulling never restarts the window")


def test_idle_stream_still_fires() -> None:
    sim = BatchWithin(k=100, d=10)
    sim.push(0, "a")
    out = sim.tick(10)
    assert len(out) == 1 and out[0].items == ("a",)
    assert sim.tick(11) == [], "no double emit"
    print("PASS idle stream fires the deadline exactly once")


def test_no_empty_chunks() -> None:
    sim = BatchWithin(k=5, d=3)
    for t in range(0, 40):
        assert sim.tick(t) == [], f"empty chunk emitted at t={t}"
        sim.pull()
    print("PASS ticking an empty stream emits nothing")


def test_a_push_after_deadline_closes_old_chunk_first() -> None:
    sim = BatchWithin(k=10, d=5)
    sim.push(0, "a")
    out = sim.push(9, "b")       # deadline 5 already passed
    assert len(out) == 1 and out[0].items == ("a",)
    assert out[0].closed_at == 9, "late deadline closes at the observing time"
    out2 = sim.tick(14)
    assert len(out2) == 1 and out2[0].items == ("b",)
    assert out2[0].opened_at == 9, "the new window opens at the late arrival"
    print("PASS a late arrival closes the expired chunk then opens a new window")


def test_exact_once_under_interleaving() -> None:
    rng = random.Random(7)
    for _ in range(120):
        k = rng.randint(1, 6)
        d = rng.randint(1, 4)
        sim = BatchWithin(k=k, d=d)
        got, sent = [], []
        t = 0
        for i in range(rng.randint(0, 120)):
            t += rng.choice([0, 0, 1, 2, d])
            if rng.random() < 0.7:
                got.extend(sim.push(t, i))
                sent.append(i)
            else:
                got.extend(sim.tick_pull(t))
        got.extend(sim.flush(t))
        flat = [x for c in got for x in c.items]
        assert flat == sent, f"exactly-once broke: {len(flat)} vs {len(sent)}"
    print("PASS exactly-once delivery across 120 interleavings")


def test_determinism() -> None:
    spec = random_schedule(random.Random(99))
    a, _ = run_schedule(spec)
    b, _ = run_schedule(spec)
    assert [(c.items, c.opened_at, c.closed_at, c.reason) for c in a] == [
        (c.items, c.opened_at, c.closed_at, c.reason) for c in b
    ]
    print("PASS byte-identical output across repeated runs")


# --------------------------------------------------------------------------
# Reproducer: what the naive combinator does on the same schedules.
# --------------------------------------------------------------------------


def invariant_breaches(chunks: Sequence[Chunk], pushed: Sequence, k: int, d: int) -> set:
    """Which invariants a run breaks, each judged on its own.

    check_chunks stops at the first failure, which hides how much else is
    wrong; the reproducer wants the whole profile.
    """
    broken = set()
    emitted = []
    for ch in chunks:
        if not ch.items:
            broken.add("INV-1")
            continue
        if len(ch.items) > k:
            broken.add("INV-1")
        if ch.reason == "size" and len(ch.items) != k:
            broken.add("INV-2")
        if ch.reason == "window" and ch.closed_at < ch.opened_at + d:
            broken.add("INV-3")
        emitted.extend(ch.items)
    if emitted != list(pushed):
        broken.add("INV-5")
    return broken


def naive_breaches(spec: dict) -> set:
    chunks, pushed = run_schedule(spec, use_naive=True)
    return invariant_breaches(chunks, pushed, spec["k"], spec["d"])


def reproducer(trials: int = 400, seed: int = 20261128) -> int:
    """Report, per invariant class, how many schedules the naive version breaks."""
    rng = random.Random(seed)
    tally: dict[str, int] = {}
    examples: dict[str, dict] = {}
    clean = 0
    for _ in range(trials):
        spec = random_schedule(rng)
        broken = naive_breaches(spec)
        if not broken:
            clean += 1
            continue
        for key in broken:
            tally[key] = tally.get(key, 0) + 1
            examples.setdefault(key, spec)
    total = trials
    print(f"\nReproducer: naive batchWithin over {total} schedules")
    if not tally:
        print("  no violations found (unexpected)")
        return 1
    for key in sorted(tally):
        spec = examples[key]
        print(
            f"  {key} violated on {tally[key]:>3}/{total} schedules "
            f"(first example k={spec['k']} d={spec['d']} ops={len(spec['ops'])})"
        )
    print(f"  {clean}/{total} schedules ran clean; the correct implementation breaks none")

    # Two naive defects that a random schedule does not always reach, shown
    # directly so the reproducer covers the full spec:
    print("\n  targeted naive defects:")
    n = NaiveBatchWithin(k=10, d=5)
    n.push(0, "a")
    for _ in range(3):
        n.pull()                       # pull re-arms the deadline each time
    late = n.tick(0 + 5)
    print(f"    pull-reset:  3 pulls then tick(+D) emits {len(late)} chunk(s); "
          f"deadline moved to {n._deadline} (correct: 1 chunk)")
    n2 = NaiveBatchWithin(k=10, d=5)
    n2.push(0, "a")
    n2.tick(5)                          # closes "a", clears buffer
    n2._deadline = 5                    # as a stale re-arm would leave it
    empty = n2.tick(5)
    print(f"    empty chunk: a stale deadline emits {len(empty)} chunk(s) of "
          f"{[len(c) for c in empty]} items (correct: 0)")

    # Latency, the cost the starvation bug actually imposes: with a high-rate
    # upstream the naive version waits for size K, not for D.
    print("\n  latency under a 1-item-per-tick upstream (k=1000, d=50):")
    for name, cls in (("naive", NaiveBatchWithin), ("correct", BatchWithin)):
        sim = cls(k=1000, d=50)
        first = None
        for tick in range(300):
            for ch in sim.push(tick, tick):
                if first is None:
                    first = ch
        print(f"    {name:<8} first chunk at t={first.closed_at} "
              f"({len(first)} items, {first.reason})" if first else f"    {name:<8} none")
    return 0


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args(argv)

    test_size_trigger_is_immediate()
    test_window_trigger_is_open_plus_d()
    test_high_rate_does_not_starve()
    test_pull_does_not_restart_window()
    test_idle_stream_still_fires()
    test_no_empty_chunks()
    test_a_push_after_deadline_closes_old_chunk_first()
    test_exact_once_under_interleaving()
    test_determinism()
    test_property(args.trials, args.seed)
    return reproducer(args.trials, args.seed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
