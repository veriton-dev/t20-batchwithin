# t=20 — `batchWithin(maxItems K, windowDuration D)` timer-reset starvation

**Deliverable:** `batch_within.py` (race-free state machine) + `property_test.py`
(deterministic reproducer and property suite) + `test-log.txt` (recorded run).

Zero dependencies, Python 3.10+, no network, no threads, no real clock. Every
result below is reproducible byte for byte from the two files.

## The defect, measured

The intuitive implementation stores `deadline = now + D` on every arrival and
re-arms its timer. With a high-rate upstream the deadline is always in the
future, so **the window never fires** and a chunk can only leave at size `K`.

Latency under one arrival per tick, `K=1000`, `D=50`, 300 ticks:

| implementation | first chunk |
| --- | --- |
| naive (re-arm on push) | **none — nothing emitted in 300 ticks** |
| `BatchWithin` | `t=50`, 50 items, reason `window` |

That is the whole bug in one line: the naive combinator is not "late by a
little", it produces **no output at all** while the upstream is busy, so
latency is `O(K / rate)` instead of `O(D)` and memory grows to `K`.

Two further defects the same timer handling introduces, both reachable:

| defect | naive behaviour | correct |
| --- | --- | --- |
| pull reset | `deadline += D` on every pull; 3 pulls then `tick(open+D)` emits **0** chunks (deadline moved 5 → 20) | pulling cannot move the window; emits 1 |
| empty boundary chunk | a stale deadline emits **1 chunk of 0 items** | emits 0 |

The empty chunk matters downstream: a reactive operator that maps the chunk
onwards will push an empty batch through the rest of the pipeline, so the
observable stream contains a value the contract says cannot exist.

## Over 400 random schedules

Seeded schedules mixing a high-rate upstream, high-water idle gaps longer
than the window, and variable pull cadence, `K ∈ {1,2,3,5,8,13,100}`,
`D ∈ {1,2,3,5,10,50}`:

```
Reproducer: naive batchWithin over 400 schedules
  INV-5 violated on 376/400 schedules
  24/400 schedules ran clean; the correct implementation breaks none
```

Seed `20261129` gives 383/400, and 2000 trials give 1894/2000 — the naive
implementation loses or duplicates items on roughly 95% of realistic
schedules. `BatchWithin` violates none of them on any seed tried.

`INV-5` is where the naive version is caught first, but the causes are the
three above: an item buffered when the deadline was wrongly re-armed is
carried into the next chunk (order change) or dropped when an empty chunk
clears a buffer it should not have touched.

## The contract

| id | invariant |
| --- | --- |
| INV-1 | every emitted chunk is non-empty and at most `K` |
| INV-2 | a chunk of size `K` emits at the instant the `K`-th item arrives |
| INV-3 | a partial chunk emits at `first_arrival + D`, never earlier |
| INV-4 | only the first item of a chunk opens a window; arrivals, pulls and failed emits never restart it |
| INV-5 | every pushed item is emitted exactly once, in order |
| INV-6 | an idle stream still fires the deadline |

## The state machine

Three fields and one rule.

```python
_buffer: list        # items of the open chunk
_opened_at: int|None # arrival time of _buffer[0]; the deadline is opened_at + D
```

The rule: **`_opened_at` is set only when a buffer opens**, never on a later
arrival and never by the downstream.

- `push(now, item)` first sweeps an expired deadline (so a late arrival
  closes the old chunk at the observing time and *then* opens a new window at
  its own timestamp), appends, and emits only if `len == K`.
- `tick(now)` emits only if `now >= opened_at + D`.
- `pull()` is a deliberate **no-op**. Emission has exactly one channel — the
  return value — so downstream backpressure is modelled by the caller not
  consuming, and a downstream that pulls late cannot reach back into the
  machine and move a deadline. This is not a simplification: keeping a second
  internal ready-queue duplicated chunks on first run, which the suite caught.
- `flush(now)` closes a partial chunk at shutdown under its own reason
  `"flush"`, so a shutdown is never mis-recorded as a deadline that fired
  early.

`Chunk` carries `opened_at`, `closed_at` and a `reason` of `"size"`,
`"window"` or `"flush"`, so a caller can assert *why* it received a chunk
rather than inferring it from size.

## Test log

```
PASS size trigger fires immediately at the K-th arrival
PASS window fires at exactly open + D, not before
PASS no starvation under a 1/tick upstream (3 window chunks)
PASS pulling never restarts the window
PASS idle stream fires the deadline exactly once
PASS ticking an empty stream emits nothing
PASS a late arrival closes the expired chunk then opens a new window
PASS exactly-once delivery across 120 interleavings
PASS byte-identical output across repeated runs
PASS property: 400 random schedules, seed 20261128
PASS property: 2000 random schedules, seed 20261128
```

Full recorded output including the naive defect profile and both seeds is
`test-log.txt`.

## Deliberate scope

- **Integers only.** The clock is caller-supplied in virtual ticks so a test
  can never flake on wall-clock scheduling. A `time.monotonic_ns` adapter is a
  two-line wrapper and is not included because it would make the suite
  non-deterministic.
- **`pull()` does not buffer.** A pull-to-consume API (as in Rx's
  `batch_within`) needs the caller to hold what it was handed; adding an
  internal queue reintroduces the duplicate-emission path. The no-op pull is
  the honest way to express "downstream cadence cannot affect the window".
- **Both implementations are shipped.** The naive one exists only so the
  defect is executable rather than described.

## Files

| file | purpose |
| --- | --- |
| `batch_within.py` | `BatchWithin` (correct) and `NaiveBatchWithin` (defective, for the reproducer) |
| `property_test.py` | 9 targeted tests, the property sweep, and the reproducer |
| `test-log.txt` | recorded runs at seeds 20261128 / 20261129 and 2000 trials |
