"""Planning inputs, integer execution and ex post accounting are separated."""

import heapq
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .grid import C
from .p2p import U, V, matrix


def divide(a, b):
    a, b = np.broadcast_arrays(np.array(a, float), np.array(b, float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def spread(start, end, n):
    # Integrate half-open intervals over hourly bins without rounding.
    start, end = np.clip(start, 0, n), np.clip(end, 0, n)
    i, j = start.astype(int), end.astype(int)
    jump = np.bincount(i, minlength=n + 1) - np.bincount(j, minlength=n + 1)
    return (
        jump.cumsum()
        - np.bincount(i, start - i, minlength=n + 1)
        + np.bincount(j, end - j, minlength=n + 1)
    )[:n]


def scenario(dataset, seed, shares, target, active=None, days=None):
    cfg = C[dataset]
    stat = json.load(open(f"inputs/{dataset}_stats.json"))
    active = active if active is not None else C["active_tdp"]
    n = round(stat["mean"] / target)
    cap = np.asarray(C["capacity_weights"]) * n
    c = cap.astype(int)
    c[np.argsort(c - cap)[: n - c.sum()]] += 1
    # CPU pools in 8-card node equivalents, proportional shares; minimum single-host size
    cpu = np.maximum(c * C["cpu_per_gpu"], C["cpu_node_floor"])
    pue = np.array(C["pue"])
    idle = c * (cfg["idle_gpu_kW"] + C["it_per_card_kW"]) * pue / 1000
    beta = (cfg["tdp_kW"] * active - cfg["idle_gpu_kW"]) * pue / 1000
    j = pd.read_parquet(f"inputs/{dataset}_{seed}.parquet")
    origin = cfg["offset_s"]
    arr = (j.arrival_time.to_numpy() + origin) / 3600
    hours = (days or cfg["days"] + C["tail_days"]) * 24
    rng = np.random.default_rng(seed + C["owner_seed_offset"])
    owners = np.searchsorted(np.cumsum(C["shares"][shares]), rng.random(len(j)) * 100)
    if shares == "D":
        owners = (owners + (arr // 24).astype(int)) % 4
    mobile = rng.random(len(j)) < C["migration_fraction"]
    data = rng.uniform(*C["data_GB"], len(j))

    def arrcol(col):
        return j[col].to_numpy()

    def date(col):
        return (arrcol(col) + origin) / 3600

    due = date("due_time")
    pred = arrcol("forecast") / 3600
    # No current-day actual arrivals enter the day's input. The map is lagged below.
    stream = np.zeros((hours, 4, 3))
    for k in range(4):
        idx = (owners == k) & (arr < hours)
        hour = arr[idx].astype(int)
        for ch, mask in enumerate((np.ones(len(arr), bool), mobile, due >= arr + pred + 1)):
            # Arrival cohort work in GPU-hours. No use of historical starts or ends.
            stream[:, k, ch] = np.bincount(hour, pred[idx] * mask[idx], minlength=hours)
    prior = np.zeros_like(stream)
    for t in range(24, hours, 24):
        prior[t : t + 24] = stream[max(0, t - 24 * C["history_days"]) : t].reshape(-1, 24, 4, 3).mean(0)
    m = pd.read_csv("inputs/aemo.csv").iloc[:hours]
    rrp = m.RRP.to_numpy()
    demand = m.TOTALDEMAND.to_numpy()
    curr = C["aud_per_contract_unit"]
    assert (arrcol("cpu_count") <= cpu.min()).all() and np.all(np.diff(arr) >= 0)
    return SimpleNamespace(
        dataset=dataset,
        shares=shares,
        seed=seed,
        target=target,
        active=active,
        cap=c,
        cpu=cpu,
        idle=idle,
        beta=beta,
        n=len(j),
        T=hours,
        rrp=rrp,
        demand=demand,
        forecast_price=np.r_[np.full(24, C["cold_rrp"]), rrp[:-24]],
        forecast_base=np.r_[np.full(24, C["cold_demand"]), demand[:-24]],
        id=arrcol("job_id"),
        arr=arr,
        owner=owners,
        mobile=mobile,
        data=data,
        prior=prior,
        due=due,
        deadline=date("deadline"),
        cpu_req=arrcol("cpu_count"),
        pred=pred,
        runtime=arrcol("actual_runtime") / 3600,
        revenue=arrcol("min_price") * curr,
        fine0=arrcol("penalty_base") * curr,
        fine1=arrcol("penalty_max") * curr,
        dead=arrcol("penalty_dead") * curr,
    )


def forecast(past, cap, booked):
    # Newly forecast work must be used once, exported, or retained as backlog.
    # Carry today's excess across slots first, then expose only unplaced work.
    d, mobile, flex = past.transpose(2, 0, 1).copy()
    space = np.maximum(cap - booked, 0)
    for t in range(23):
        excess = np.maximum(0, d[t] - space[t])
        # Retain the mobile portion for possible export. Propagate local backlog.
        carry = np.maximum(0, excess - mobile[t])
        d[t] -= carry
        flex[t] = np.minimum(d[t], flex[t])
        d[t + 1] += carry
    x = np.minimum(d, space)
    z = np.maximum(0, np.minimum.reduce([flex[::2], x[::2], space[1::2] - x[1::2]]))
    z[d[::2] > space[::2]] = 0
    return d, mobile, x, z


class Dispatch:
    def __init__(self, s):
        self.s = s
        self.running = [[] for _ in range(4)]
        self.ready = [[] for _ in range(4)]
        self.waiting = [[] for _ in range(4)]
        self.free = s.cpu.copy()
        self.start = np.full(s.n, np.inf)
        self.end = np.full(s.n, np.inf)
        self.ready_at = s.arr.copy()
        self.execute = s.owner.copy()
        self.rate = np.zeros(s.n)
        self.transfer = np.zeros(s.n)
        self.link = np.zeros((4, 4))
        self.defer = np.zeros(s.n)
        self.estimated = np.zeros((s.T, 4, 4))

    def booked(self, t):
        # Only identifiers, elapsed time and submitted predictions cross this boundary.
        ret = np.zeros((24, 4))
        s = self.s
        for k in range(4):
            ids = [j for _, j in self.running[k]]
            if ids:
                remain = np.maximum(C["forecast_residual_floor_h"], s.pred[ids] - (t - self.start[ids]))
                ret[:, k] = spread(np.zeros(len(ids)), remain, 24)
            backlog = sum(s.pred[j] for _, j in self.waiting[k])
            future = np.zeros(24)
            for r, j in self.ready[k]:
                future[min(23, int(max(0, r - t)))] += s.pred[j]
            if backlog or future.any():
                for u in range(24):
                    backlog += future[u]
                    take = min(s.cap[k] - ret[u, k], backlog)
                    ret[u, k] += take
                    backlog -= take
        return ret.clip(0, s.cap)

    def allocate(self, t, plan):
        s = self.s
        # Dispatch whole jobs against signed quotas, no look-ahead to arrivals or completions.
        flow = np.maximum(0, matrix(plan["w"]))
        budget = flow.cumsum(0)
        cash = matrix(np.ones_like(plan["p"]))
        cash[:, U, V] = plan["p"]
        cash[:, V, U] = plan["p"]
        quoted = (flow * cash).cumsum(0) / np.maximum(budget, 1e-15)
        used = np.zeros((4, 4))
        delay = plan["delay"].copy()
        lo, hi = np.searchsorted(s.arr, [t, t + 24])
        for j in range(lo, hi):
            a = s.arr[j]
            i = s.owner[j]
            u = int(a) - t
            r = s.pred[j]
            dest = i
            if s.mobile[j] and budget[u, i].max() > 0:
                left = budget[u, i] - used[i]
                k = int(np.argmax(left))
                if left[k] >= r:
                    received = (
                        max(a, self.link[i, k])
                        + (s.data[j] * 8000 / C["bandwidth_Mbps"] + C["rtt_s"]) / 3600
                    )
                    if received + r <= s.deadline[j]:
                        dest = k
                        self.link[i, k] = received
                        self.transfer[j] = received - a
                        used[i, k] += r
                        self.estimated[t + u, i, k] += r
                        self.rate[j] = quoted[u, i, k]
                        self.ready_at[j] = received
            if (
                dest == i
                and delay[u, i] > 0
                and a + r + 1 <= s.due[j]
                and delay[u, i] >= r * C["launch_rounding"]
            ):
                delay[u, i] -= r
                self.ready_at[j] = a + 1
                self.defer[j] = 1
            self.execute[j] = dest
            heapq.heappush(self.ready[dest], (self.ready_at[j], j))
        for k in range(4):
            self.advance(k, t, t + 24)

    def advance(self, k, t, until):
        s = self.s
        running, arrivals, q = self.running[k], self.ready[k], self.waiting[k]
        while True:
            while running and running[0][0] <= t:
                _, j = heapq.heappop(running)
                self.free[k] += s.cpu_req[j]
            if t >= until:
                break
            while arrivals and arrivals[0][0] <= t:
                _, j = heapq.heappop(arrivals)
                heapq.heappush(q, (s.due[j], j))
            while q and len(running) < s.cap[k] and self.free[k] >= s.cpu_req[q[0][1]]:
                _, j = heapq.heappop(q)
                self.start[j] = t
                self.free[k] -= s.cpu_req[j]
                # Only the execution event calendar may use the hidden duration.
                self.end[j] = t + s.runtime[j]
                heapq.heappush(running, (self.end[j], j))
            t = min(until, running[0][0] if running else np.inf, arrivals[0][0] if arrivals else np.inf)

    def ledger(self):
        s = self.s
        assert s.arr.max() < s.T
        completed = self.end <= s.T
        ok = completed & (self.end <= s.due)
        ran = np.minimum(self.end, s.T) - np.minimum(self.start, s.T)
        delivered = np.where(ok, s.runtime, 0.0)
        fine = np.where(
            ~completed | (self.end > s.deadline),
            s.dead,
            np.where(
                ok,
                0,
                s.fine0
                + (s.fine1 - s.fine0)
                * (np.minimum(self.end, s.deadline) - s.due)
                / np.maximum(s.deadline - s.due, 1e-12),
            ),
        )
        mig = self.execute != s.owner
        # One contract, one fine. Settlement of delivered remote compute is metered by card-hour.
        pay = ran * self.rate
        busy = np.stack(
            [spread(self.start[self.execute == k], self.end[self.execute == k], s.T) for k in range(4)],
            1,
        )
        assert np.max(busy - s.cap) < 1e-6 and abs(busy.sum() - ran.sum()) < 1e-5
        assert np.all(self.start >= self.ready_at)

        def times(x):
            return np.where(x <= s.T, x, np.nan)

        log = pd.DataFrame(
            dict(
                id=s.id,
                owner=s.owner + 1,
                executor=self.execute + 1,
                arrival=s.arr,
                due=s.due,
                deadline=s.deadline,
                pred=s.pred,
                actual_reference=s.runtime,
                start=times(self.start),
                finished=times(self.end),
                ready=self.ready_at,
                deferral=self.defer,
                delay=self.transfer,
                GB=s.data * mig,
                external=s.data * mig * C["aud_GB"],
                amount=pay,
                unit_price=self.rate,
                worked=ran,
                delivered=delivered,
                completed=completed,
                on_time=ok,
                revenue=s.revenue,
                fine=fine,
                cpu=s.cpu_req,
            )
        )
        return busy, log
