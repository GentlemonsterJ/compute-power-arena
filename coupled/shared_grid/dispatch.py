"""Non-preemptive, single-card whole jobs under a common firm MW limit.

Only the event calendar observes an execution duration when a job starts. Planning
gets forecasts for active work, waiting work and already known inbound transfers.
"""
from heapq import heappop, heappush

import numpy as np
import pandas as pd

from src.grid import C
from src.workload import spread


class Dispatch:
    def __init__(self, s, F=np.inf):
        self.s = s
        self.F = float(F)
        self.N = n = len(s.cap)
        self.base = float(s.idle.sum())
        if not self.F >= self.base or np.any(s.beta <= 0):
            raise ValueError("Invalid shared capacity or incremental power")
        self.running = [[] for _ in range(n)]
        self.ready = [[] for _ in range(n)]
        self.waiting = [[] for _ in range(n)]
        self.free = s.cpu.copy()
        self.start = np.full(s.n, np.inf)
        self.end = np.full(s.n, np.inf)
        self.ready_at = np.asarray(s.arr, dtype=float).copy()
        self.execute = s.owner.copy()
        self.rate = np.zeros(s.n)
        self.transfer = np.zeros(s.n)
        self.link = np.zeros((n, n))
        self.defer = np.zeros(s.n)
        self.grid_wait = np.zeros(s.n)
        self.estimated = np.zeros((s.T, n, n))
        self.clock = 0
        self.next_job = 0
        self.diagnostics = {
            "instant_peak": np.zeros(s.T),
            "event_mwh": np.zeros(s.T),
            "blocked_h": np.zeros(s.T),
            "blocked_dc_h": np.zeros((s.T, n)),
            "borrowed_h": np.zeros((s.T, n)),
        }

    def booked(self, t):
        """Predicted GPU-hours of prior commitments at the day's boundary."""
        assert t == self.clock
        s = self.s
        ret = np.zeros((24, self.N))
        for i in range(self.N):
            ids = [j for _, j in self.running[i]]
            if ids:
                remain = np.maximum(C["forecast_residual_floor_h"], s.pred[ids] - (t - self.start[ids]))
                ret[:, i] = spread(np.zeros(len(ids)), remain, 24)
            backlog = sum(s.pred[j] for _, j in self.waiting[i])
            known = np.zeros(24)
            for r, j in self.ready[i]:
                known[min(23, int(max(0, r - t)))] += s.pred[j]
            if backlog or known.any():
                for u in range(24):
                    backlog += known[u]
                    take = min(s.cap[i] - ret[u, i], backlog)
                    ret[u, i] += take
                    backlog -= take
        return ret.clip(0, s.cap)

    def _arrive(self, j, u, budget, quote, used, delay):
        """Only elapsed intra-day bilateral quotas are available at arrival."""
        s = self.s
        a, i, r = s.arr[j], s.owner[j], s.pred[j]
        dest = i
        if s.mobile[j] and budget[u, i].max() > 0:
            left = budget[u, i] - used[i]
            k = int(np.argmax(left))
            if left[k] >= r and k != i:
                ready = max(a, self.link[i, k]) + (
                    s.data[j] * 8000 / C["bandwidth_Mbps"] + C["rtt_s"]
                ) / 3600
                if ready + r <= s.deadline[j]:
                    dest = k
                    self.link[i, k] = ready
                    self.transfer[j] = ready - a
                    used[i, k] += r
                    self.estimated[int(a), i, k] += r
                    self.rate[j] = quote[u, i, k]
                    self.ready_at[j] = ready
        if (dest == i and delay[u, i] > 0 and a + r + 1 <= s.due[j]
                and delay[u, i] >= r * C["launch_rounding"]):
            delay[u, i] -= r
            self.ready_at[j] = a + 1
            self.defer[j] = 1
        self.execute[j] = dest
        heappush(self.ready[dest], (self.ready_at[j], j))

    def allocate(self, t, plan):
        """Advance a day, with one shared event calendar for all centers."""
        assert self.clock == t and t % 24 == 0
        s = self.s
        n = self.N
        flow = np.maximum(0, plan["w"])
        budget = flow.cumsum(0)
        quote = (flow * plan["p"]).cumsum(0) / np.maximum(budget, 1e-15)
        used = np.zeros((n, n))
        delay = plan["delay"].copy()
        reserved = ((plan["confirmed"] - s.idle) / s.beta).clip(0, s.cap)
        beta = s.beta.tolist()
        caps = s.cap.tolist()
        work = [len(r) for r in self.running]
        q, active, ready = self.waiting, self.running, self.ready
        power = self.base + sum(b * w for b, w in zip(beta, work))
        limit = self.F + 1e-12
        assert power <= limit
        until = min(t + 24, s.T)
        now = float(t)
        diag = self.diagnostics
        while True:
            # Release all resources simultaneously before considering new starts.
            for i in range(n):
                while active[i] and active[i][0][0] <= now:
                    _, j = heappop(active[i])
                    self.free[i] += s.cpu_req[j]
                    work[i] -= 1
                    power -= beta[i]
            if now >= until:
                break
            h = int(now)
            u = h - t
            while self.next_job < s.n and s.arr[self.next_job] <= now:
                self._arrive(self.next_job, u, budget, quote, used, delay)
                self.next_job += 1
            for i in range(n):
                while ready[i] and ready[i][0][0] <= now:
                    _, j = heappop(ready[i])
                    heappush(q[i], (s.due[j], j))
            while True:
                # Respect EDF inside a center. Across centers first fulfill the
                # largest uncovered reservation (GPU equivalents); allow borrowing.
                choice = None
                blocked = []
                for i in range(n):
                    if not q[i] or work[i] >= caps[i]:
                        continue
                    due, j = q[i][0]
                    if self.free[i] < s.cpu_req[j]:
                        continue
                    if power + beta[i] > limit:
                        blocked.append((i, j))
                        continue
                    key = (min(0., work[i] - reserved[u, i]), due, j, i)
                    if choice is None or key < choice:
                        choice = key
                if choice is None:
                    break
                _, _, j, i = choice
                heappop(q[i])
                self.start[j] = now
                self.free[i] -= s.cpu_req[j]
                work[i] += 1
                power += beta[i]
                # No policy code sees an unreleased job's completion date.
                self.end[j] = now + s.runtime[j]
                heappush(active[i], (self.end[j], j))
                assert self.free[i] >= 0 and work[i] <= caps[i] and power <= limit
            nxt = float(h + 1)
            if self.next_job < s.n:
                nxt = min(nxt, s.arr[self.next_job])
            for i in range(n):
                if ready[i]:
                    nxt = min(nxt, ready[i][0][0])
                if active[i]:
                    nxt = min(nxt, active[i][0][0])
            dt = nxt - now
            assert dt > 0
            diag["instant_peak"][h] = max(diag["instant_peak"][h], power)
            diag["event_mwh"][h] += dt * power
            if blocked:
                diag["blocked_h"][h] += dt
                for i, j in blocked:
                    diag["blocked_dc_h"][h, i] += dt
                    self.grid_wait[j] += dt
            for i in range(n):
                if work[i] > reserved[u, i]:
                    diag["borrowed_h"][h, i] += dt * (work[i] - reserved[u, i])
            now = nxt
        self.clock = until
        assert np.all(used <= budget[-1] + 1e-8)

    def ledger(self):
        """Ex post settlement of one window, one fine per original order."""
        s = self.s
        assert self.clock == s.T and self.next_job == s.n
        completed = self.end <= s.T
        ok = completed & (self.end <= s.due)
        ran = np.minimum(self.end, s.T) - np.minimum(self.start, s.T)
        delivered = np.where(ok, s.runtime, 0.0)
        fine = np.where(
            ~completed | (self.end > s.deadline),
            s.dead,
            np.where(
                ok, 0,
                s.fine0 + (s.fine1 - s.fine0) * (np.minimum(self.end, s.deadline) - s.due)
                / np.maximum(s.deadline - s.due, 1e-12),
            ),
        )
        mig = self.execute != s.owner
        busy = np.stack(
            [spread(self.start[self.execute == k], self.end[self.execute == k], s.T)
             for k in range(self.N)], 1
        )
        assert np.max(busy - s.cap) < 1e-6 and abs(busy.sum() - ran.sum()) < 1e-5
        assert np.all(self.start >= self.ready_at)
        assert np.allclose(self.base + busy @ s.beta, self.diagnostics["event_mwh"], atol=1e-10, rtol=0.)
        assert self.diagnostics["instant_peak"].max() <= self.F + 1e-12
        assert np.isclose(self.grid_wait.sum(), self.diagnostics["blocked_dc_h"].sum())

        def times(x):
            return np.where(x <= s.T, x, np.nan)

        log = pd.DataFrame(dict(
            id=s.id, owner=s.owner + 1, executor=self.execute + 1, arrival=s.arr,
            due=s.due, deadline=s.deadline, pred=s.pred, actual_reference=s.runtime,
            start=times(self.start), finished=times(self.end), ready=self.ready_at,
            deferral=self.defer, delay=self.transfer, GB=s.data * mig,
            external=s.data * mig * C["aud_GB"], amount=ran * self.rate,
            unit_price=self.rate, worked=ran, delivered=delivered, completed=completed,
            on_time=ok, revenue=s.revenue, fine=fine, cpu=s.cpu_req,
            grid_wait=self.grid_wait,
        ))
        return busy, log
