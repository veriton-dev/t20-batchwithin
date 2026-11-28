"""batchWithin(K, D): a race-free, deterministic state machine.

The contract
------------
An infinite, high-rate upstream pushes items. A downstream consumer pulls with
variable backpressure. The combinator emits chunks such that:

  INV-1  Every emitted chunk is non-empty: 1 <= len(chunk) <= K.
  INV-2  A chunk of size K is emitted the instant the K-th item arrives. No
         waiting for the window; the size trigger wins immediately.
  INV-3  A partial chunk is emitted at exactly `first_arrival + D`, where
         first_arrival is the arrival time of the chunk's first item. Never
         earlier, never later.
  INV-4  The window is started by the first item of a chunk and by nothing
         else. Later arrivals do not restart it, and neither does a pull, a
         drain, or a failed emit. (Restarting on any of those is the
         "timer-reset starvation" bug this module exists to prevent.)
  INV-5  Every pushed item is emitted exactly once, in arrival order. No loss,
         no duplication, no reordering, across any interleaving of pushes,
         ticks and pulls.
  INV-6  When the upstream goes idle after a partial chunk, the deadline still
         fires. An idle stream does not hold a partial chunk forever.

Why the naive version dies
--------------------------
The intuitive implementation stores `deadline = now + D` on every push and
re-arms a timer. With a high-rate upstream, `deadline` is always in the future,
so the deadline branch never runs and the buffer grows without bound until K
flushes it. That is starvation: latency becomes O(K / rate) instead of O(D).
A second variant re-arms on pull, which starves even harder under variable
downstream pull. A third emits whatever is buffered when the timer fires,
including an empty list, producing empty boundary chunks.

Interface
---------
    sim = BatchWithin(k=100, d=50)
    sim.push(t, item)   -> list[Chunk]   # accept one arrival, emit what closes
    sim.tick(t)         -> list[Chunk]   # deadline sweep at time t
    sim.flush(t)        -> list[Chunk]   # shutdown: close a partial chunk

Emission has exactly one channel: the returned list. Backpressure is modelled
by the caller simply not consuming what it was handed, so a downstream that
pulls late cannot reach back into the machine and move a deadline. `pull()` is
therefore defined to be a no-op that returns nothing, and exists so that a
caller written against the queue style still runs: it is the proof that a pull
has no effect on state. Keeping a second internal ready-queue would let a
chunk be reported twice, once by return value and once by pull, which is the
duplication bug this module's own test suite caught on first run.

Times are caller-supplied integers in a monotonic virtual clock. The module
never reads a real clock, never spawns a thread, and never depends on
scheduling, so every run is byte-for-byte reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, Iterable, List, Optional, Sequence, TypeVar

T = TypeVar("T")

K_DEFAULT = 100
D_DEFAULT = 50


@dataclass(frozen=True)
class Chunk(Generic[T]):
    """One emitted chunk: its items and why it closed."""

    items: tuple
    opened_at: int
    closed_at: int
    reason: str  # "size" | "window" | "flush"

    def __len__(self) -> int:
        return len(self.items)


@dataclass
class BatchWithin(Generic[T]):
    """Deterministic K-or-D batcher. See module docstring for the invariants."""

    k: int = K_DEFAULT
    d: int = D_DEFAULT
    _buffer: List[T] = field(default_factory=list, repr=False)
    _opened_at: Optional[int] = field(default=None, repr=False)
    # Bookkeeping for the invariant checker, not used by the state machine.
    _emitted: int = field(default=0, repr=False)
    _pushed: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if self.d < 1:
            raise ValueError("d must be >= 1")

    # -- upstream ---------------------------------------------------------

    def push(self, now: int, item: T) -> List[Chunk]:
        """Accept one arrival at time `now`.

        Opens a window if none is open. Emits immediately on a full chunk.
        Never touches an already-open window's deadline.
        """
        out: List[Chunk] = []
        out.extend(self._sweep(now))  # a deadline may have expired first
        if self._opened_at is None:
            self._opened_at = now
        self._buffer.append(item)
        self._pushed += 1
        if len(self._buffer) >= self.k:
            out.append(self._close(now, "size"))
        return out

    def extend(self, now: int, items: Iterable[T]) -> List[Chunk]:
        out: List[Chunk] = []
        for item in items:
            out.extend(self.push(now, item))
        return out

    # -- clock ------------------------------------------------------------

    def deadline(self) -> Optional[int]:
        """The open window's deadline, or None when no window is open."""
        if self._opened_at is None:
            return None
        return self._opened_at + self.d

    def tick(self, now: int) -> List[Chunk]:
        """Fire the deadline if it has arrived. Emits at most one chunk."""
        return self._sweep(now)

    def _sweep(self, now: int) -> List[Chunk]:
        if self._opened_at is None or not self._buffer:
            return []
        if now < self._opened_at + self.d:
            return []
        return [self._close(now, "window")]

    # -- downstream -------------------------------------------------------

    def pull(self) -> List[Chunk]:
        """A no-op, by design: pulling may not move the window.

        Delivered chunks left the machine when they were returned. A pull that
        could touch state is exactly how the naive version starves.
        """
        return []

    def tick_pull(self, now: int) -> List[Chunk]:
        return self.tick(now)

    # -- internals --------------------------------------------------------

    def _close(self, now: int, reason: str) -> Chunk:
        chunk = Chunk(tuple(self._buffer), self._opened_at, now, reason)
        self._buffer.clear()
        self._opened_at = None
        self._emitted += len(chunk)
        return chunk

    # -- introspection ----------------------------------------------------

    @property
    def buffered(self) -> int:
        return len(self._buffer)

    def flush(self, now: int) -> List[Chunk]:
        """Close a partial chunk now, ignoring the deadline (shutdown path).

        The chunk is labelled "flush", not "window": no deadline fired, so
        recording it as a window close would claim D elapsed when it did not.
        """
        out: List[Chunk] = []
        out.extend(self._sweep(now))
        if self._buffer:
            out.append(self._close(now, "flush"))
        return out


# --------------------------------------------------------------------------
# The naive implementation, kept only so the reproducer can demonstrate the
# defect it has. Do not use it.
# --------------------------------------------------------------------------


@dataclass
class NaiveBatchWithin(Generic[T]):
    """Re-arms the deadline on every push and on every pull.

    Two defects, both reachable:
      * starvation  - a high-rate upstream keeps moving `deadline` forward, so
                      the window never fires and a chunk only leaves at size K
      * empty chunk - the timer path appends `self._buffer` even when it is
                      empty, emitting a zero-length boundary chunk
      * pull reset  - a pull also re-arms, so variable downstream backpressure
                      can postpone the deadline indefinitely
    """

    k: int = K_DEFAULT
    d: int = D_DEFAULT
    _buffer: List[T] = field(default_factory=list, repr=False)
    _deadline: Optional[int] = field(default=None, repr=False)
    _ready: List[Chunk] = field(default_factory=list, repr=False)
    _opened_at: int = 0

    def push(self, now: int, item: T) -> List[Chunk]:
        out: List[Chunk] = []
        if not self._buffer:
            self._opened_at = now
        self._buffer.append(item)
        self._deadline = now + self.d  # BUG: resets on every arrival
        if len(self._buffer) >= self.k:
            out.append(self._close(now, "size"))
        self._ready.extend(out)
        return out

    def tick(self, now: int) -> List[Chunk]:
        if self._deadline is not None and now >= self._deadline:
            # BUG: emits even when the buffer is empty
            chunk = self._close(now, "window")
            self._ready.append(chunk)
            return [chunk]
        return []

    def pull(self) -> List[Chunk]:
        if self._deadline is not None:
            self._deadline += self.d  # BUG: pull postpones the deadline
        out, self._ready = self._ready, []
        return out

    def tick_pull(self, now: int) -> List[Chunk]:
        return self.tick(now) + self.pull()

    def flush(self, now: int) -> List[Chunk]:
        out = self.tick(now)
        if self._buffer:
            out.append(self._close(now, "flush"))
        return out

    def _close(self, now: int, reason: str) -> Chunk:
        chunk = Chunk(tuple(self._buffer), self._opened_at, now, reason)
        self._buffer.clear()
        self._deadline = None
        return chunk
