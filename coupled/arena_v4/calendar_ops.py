"""Continuous local CPU/GPU reservations. This module has no simulator or trace dependency."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import ceil, floor, inf, isfinite, nextafter
from typing import Iterable, Iterator
from numbers import Integral


def _count(x, minimum: int) -> int:
    if isinstance(x, bool) or not isfinite(x) or int(x) != x or x < minimum:
        raise ValueError(f"invalid resource count {x!r}")
    return int(x)


def _interval(start: float, end: float) -> None:
    if not (isfinite(start) and isfinite(end) and start < end):
        raise ValueError("expected a finite interval with start < end")


@dataclass(frozen=True, slots=True)
class Span:
    """A local, simultaneous resource commitment for job jid on [start,end)."""
    jid: int | str
    start: float
    end: float
    gpu: int
    cpu: int

    def __post_init__(self):
        if isinstance(self.jid, bool) or not isinstance(self.jid, (str, Integral)):
            raise ValueError("job ID must be an integer or string")
        _interval(self.start, self.end)
        object.__setattr__(self, "gpu", _count(self.gpu, 1))
        object.__setattr__(self, "cpu", _count(self.cpu, 0))
        object.__setattr__(self, "start", float(self.start))
        object.__setattr__(self, "end", float(self.end))


class Calendar:
    """Exact half-open intervals on one site. Times in hours, work in resource-hours.

    Only put information already visible to the owner into a planning calendar.
    Actual busy times for billing belong to a separate, private calendar.
    """
    __slots__ = ("gpus", "cpus", "_jobs", "_time", "_busy")

    def __init__(self, gpus: int, cpus: int, spans: Iterable[Span] = ()):
        self.gpus = _count(gpus, 1)
        self.cpus = _count(cpus, 0)
        self._jobs = {}
        events = {}
        for span in spans:
            if span.jid in self._jobs:
                raise ValueError(f"duplicate job {span.jid!r}")
            self._jobs[span.jid] = span
            for t, sign in ((span.start, 1), (span.end, -1)):
                g, c = events.get(t, (0, 0))
                events[t] = g + sign * span.gpu, c + sign * span.cpu
        self._time = []
        self._busy = []
        g = c = 0
        # Aggregate ends and starts at the same instant, including exact handoffs.
        for t in sorted(events):
            dg, dc = events[t]
            if dg == dc == 0:
                continue
            g += dg
            c += dc
            if g > self.gpus or c > self.cpus:
                raise ValueError(f"resource capacity exceeded at {t}")
            self._time.append(t)
            self._busy.append((g, c))

    def snapshot(self) -> tuple[Span, ...]:
        return tuple(sorted(self._jobs.values(), key=lambda s: (s.start, s.end, str(s.jid))))

    def at(self, t: float) -> tuple[int, int]:
        if not isfinite(t):
            raise ValueError("invalid clock")
        i = bisect_right(self._time, t) - 1
        return self._busy[i] if i >= 0 else (0, 0)

    def fits(self, start: float, end: float, gpu: int, cpu: int) -> bool:
        _interval(start, end)
        g = self.gpus - _count(gpu, 1)
        c = self.cpus - _count(cpu, 0)
        if g < 0 or c < 0:
            return False
        i = max(0, bisect_right(self._time, start) - 1)
        for k in range(i, bisect_left(self._time, end)):
            bg, bc = self._busy[k]
            if bg > g or bc > c:
                return False
        return True

    def _split(self, t: float) -> int:
        i = bisect_left(self._time, t)
        if i == len(self._time) or self._time[i] != t:
            self._time.insert(i, t)
            self._busy.insert(i, self._busy[i - 1] if i else (0, 0))
        return i

    def _apply(self, span: Span, sign: int) -> None:
        # Insertion at a before b keeps the first index valid. Removal of merged
        # boundaries must go in descending order for the same reason.
        a = self._split(span.start)
        b = self._split(span.end)
        dg, dc = sign * span.gpu, sign * span.cpu
        for k in range(a, b):
            g, c = self._busy[k]
            self._busy[k] = g + dg, c + dc
        for k in (b, a):
            if self._busy[k] == (self._busy[k - 1] if k else (0, 0)):
                self._time.pop(k)
                self._busy.pop(k)

    def reserve(self, span: Span) -> None:
        if span.jid in self._jobs:
            raise ValueError(f"duplicate job {span.jid!r}")
        if not self.fits(span.start, span.end, span.gpu, span.cpu):
            raise ValueError(f"insufficient continuous capacity for job {span.jid!r}")
        self._apply(span, 1)
        self._jobs[span.jid] = span

    def remove(self, jid: int | str) -> Span:
        span = self._jobs.pop(jid)
        self._apply(span, -1)
        return span

    def _segments(self, start: float, end: float):
        i = bisect_right(self._time, start)
        curr = self._busy[i - 1] if i else (0, 0)
        for k in range(i, bisect_left(self._time, end)):
            t = self._time[k]
            yield start, t, curr
            start, curr = t, self._busy[k]
        yield start, end, curr

    def gaps(self, start: float, end: float, gpu: int, cpu: int) -> Iterator[tuple[float, float]]:
        """Maximal continuous windows satisfying BOTH capacity constraints."""
        g = self.gpus - _count(gpu, 1)
        c = self.cpus - _count(cpu, 0)
        if not isfinite(start) or (not isfinite(end) and end != inf):
            raise ValueError("invalid search clock")
        if g < 0 or c < 0 or end <= start:
            return
        a = start
        for lo, hi, (bg, bc) in self._segments(start, end):
            if bg > g or bc > c:
                if a < lo:
                    yield a, lo
                a = hi
        if a < end:
            yield a, end

    def earliest(self, start: float, duration: float, latest_end: float,
                 gpu: int, cpu: int) -> float | None:
        _interval(0, duration)
        for a, b in self.gaps(start, latest_end, gpu, cpu):
            if a < a + duration <= b:
                return a
        return None

    def candidates(self, start: float, duration: float, latest_end: float,
                   gpu: int, cpu: int, step: float = 0.25, *,
                   execution: float | None = None) -> tuple[float, ...]:
        """Calendar edges and tariff breakpoints. No price ranking or forced start.

        duration controls the full resource hold. Set execution to the expected
        busy time to include end-of-work price breakpoints inside a longer hold.
        """
        _interval(0, duration)
        _interval(0, step)
        if not isfinite(latest_end):
            raise ValueError("price candidates require a bounded search")
        run = duration if execution is None else execution
        _interval(0, run)
        points = set()
        for a, b in self.gaps(start, latest_end, gpu, cpu):
            if not a < a + duration <= b:
                continue
            points.add(a)
            latest = b - duration
            if latest + duration > b:
                latest = nextafter(latest, -inf)
            if latest >= a and latest + duration <= b:
                points.add(latest)
            for shift in {0.0, run}:
                lo, hi = ceil((a + shift) / step), floor((latest + shift) / step)
                for k in range(lo, hi + 1):
                    t = k * step - shift
                    if a <= t and t < t + duration <= b:
                        points.add(t)
        return tuple(sorted(points))

    def usage(self, start: float, end: float) -> tuple[float, float]:
        """Integral of scheduled resource usage in the specified half-open window."""
        _interval(start, end)
        g = c = 0.
        for a, b, (bg, bc) in self._segments(start, end):
            g += (b - a) * bg
            c += (b - a) * bc
        return g, c

    def profile(self, start: float, step: float, count: int) -> tuple[tuple[float, float], ...]:
        """Return work in each bin. Use the same expression on both sides of adjacent bins."""
        _interval(0, step)
        return tuple(self.usage(start + i * step, start + (i + 1) * step)
                     for i in range(_count(count, 0)))
