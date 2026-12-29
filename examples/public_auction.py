"""Small synthetic public-market example. Run with python examples/public_auction.py.

One fixed start per invitation. Sites observe their own committed capacity,
past announcements and the most recent closed meter. No trace or model weights.
"""
from pathlib import Path
import os
import sys

import numpy as np

COUPLED = Path(__file__).resolve().parents[1] / "coupled"
BENCHMARK = COUPLED / "benchmark_v2"
# The historical benchmark uses top-level imports and cwd-relative grid files.
sys.path[:0] = [str(COUPLED), str(BENCHMARK)]
from arena_v5.calendar_ops import Calendar, Span
from arena_v5.market import valid_offer
from arena_v5.protocol import Offer, Task
from arena_v8.demand import posterior
from arena_v82.prices import Prices, estimate, optimize

DT = 0.25  # hours per meter
CAP = np.array([3, 3, 3, 3])
IDLE = np.full(4, 0.0009)  # facility MW, including cooling
BETA = np.array([0.00055, 0.00062, 0.00066, 0.00058])  # MW per busy GPU
MKT = {"booking_mode": "firm", "tick_aud_per_gpu_h": 0.10}
# Each row lists the number of local GPUs already committed for two hours.
LOCAL = ((1, 1, 1, 1), (2, 2, 3, 2), (3, 3, 3, 3), (1, 2, 1, 0),
         (2, 2, 2, 2), (3, 3, 3, 1), (0, 1, 1, 1), (2, 1, 1, 2))


def components():
    previous = Path.cwd()
    try:
        os.chdir(BENCHMARK)
        from gridbench import Grid
        from arena_v6.half_market.market import award
        from arena_v6.half_pricing.terms import CustomerRequest, Rules
        return Grid(IDLE, BETA, CAP), award, CustomerRequest, Rules
    finally:
        os.chdir(previous)


def bid(dc, req, roster, events, last_price, weight, space):
    """All bidders use the same statistical policy, each with its own state."""
    p, fast, slow, _, _ = estimate(space, "C", events, dc, req.earliest, req, roster, weight)
    keep = req.rules.retention([req.earliest], req.samples, req.due, req.hard)
    cost = np.array([req.est * req.gpu * BETA[dc] * last_price])
    k, _, _, _, _ = optimize(space.grid, keep, cost, req.hours, p)
    return Offer(float(space.grid[k]), req.earliest), fast[k], slow[k]


def simulate(seed=101, runtimes=(1, 1.25, 1, 0.75, 1, 1.5, 1, 1)):
    """Run eight public auctions. Power dispatch includes all local work."""
    if len(runtimes) != len(LOCAL):
        raise ValueError("one execution duration per invitation required")
    grid, award, Request, Rules = components()
    space = Prices(10)
    events, rows = [], []
    last_prices = np.full(4, 80.0)
    weights = np.full(4, 0.5)
    for r, local in enumerate(LOCAL):
        now = float(2 * r)
        job = Task(id=f"demo-{r}", owner=-1, arrival=now, model="H100", gpu=1, cpu=2,
                   est=1., reserve=1.5, contract=1., due=now+1, hard=now+2, customer=1.,
                   late_rate=0.25, termination=1.25, tier="standard", mobile=False,
                   input_gb=0., output_gb=0., samples=(0.75, 1., 1., 1.25))
        rules = Rules.from_budget(job)
        # Only the platform sees the customer budget and the pending execution.
        req = Request(id=job.id, owner=-1, model=job.model, gpu=job.gpu, cpu=job.cpu,
                      est=job.est, reserve=job.reserve, hours=job.hours, earliest=now,
                      return_h=0., due=job.due, cutoff=job.due, hard=job.hard, transfer=0.,
                      input_gb=0., output_gb=0., samples=job.samples, rules=rules)
        calendars = [Calendar(CAP[i], 8, [Span("local", now, job.hard, n, 2*n)] if n else [])
                     for i, n in enumerate(local)]
        roster = tuple(i for i, cal in enumerate(calendars)
                       if cal.fits(now, job.hard, job.gpu, job.cpu))
        sealed = {i: bid(i, req, roster, events, last_prices[i], weights[i], space)
                  for i in roster}
        offers = []
        for i, (quote, _, _) in sealed.items():
            terms, status = valid_offer(quote, req, i, job, calendars[i], MKT)
            if status != "valid":
                raise ValueError(status)
            offers.append(terms)
        win, _ = award(offers, job.customer, seed, job.id, 9)
        winner = win.seller if win else None
        events.append(dict(now=now, registered=roster, winner=winner,
                           price=win.unit if win else None, hours=req.hours,
                           termination=rules.termination))
        if len(roster) > 1:
            for i, (_, fast, slow) in sealed.items():
                weights[i] = posterior(weights[i], fast, slow, i == winner)

        # Simulate the environment only after sealing the offers.
        busy = np.tile(local, (8, 1)).astype(float)
        revenue = penalty = energy_cost = 0.
        if win:
            contract = rules.sign(job, win)
            duration = runtimes[r]
            if not 0 < duration <= 2:
                raise ValueError("toy cases finish by the hard deadline")
            calendars[winner].reserve(Span(job.id, now, now+duration, job.gpu, job.cpu))
            active = np.clip(duration - np.arange(8)*DT, 0, DT)
            busy[:, winner] += active / DT
            revenue = contract.customer
            penalty = contract.penalty(now+duration)
        mw = IDLE + BETA * busy
        settled = grid.clear(mw, np.full(8, 8500.), np.full(8, 80.))
        last_prices = settled["price"][-1]
        if win:
            energy_cost = float(active @ settled["price"][:, winner]) * BETA[winner]
        rows.append(dict(round=r+1, participants=len(roster), winner=winner,
                         bids={i: o.unit for i, (o, _, _) in sealed.items()},
                         revenue=revenue, penalty=penalty, energy=energy_cost,
                         margin=revenue-penalty-energy_cost,
                         max_loading=float(settled["actual_ratio"].max()),
                         backup_mwh=float(settled["backup"].sum()*DT),
                         max_price=float(settled["price"].max()),
                         balance_error=float(abs(settled["utility"] + settled["backup"]
                                                 - settled["base"] - mw.sum(axis=1)).max())))
    return rows


if __name__ == "__main__":
    results = simulate()
    print("Synthetic example | AUD | prices in AUD/MWh")
    print("round bids winner payment     SLA  energy  margin  peak price")
    for row in results:
        dc = row["winner"]
        name = "-" if dc is None else f"DC{dc+1}"
        print(f"{row['round']:5} {row['participants']:4} {name:>6} {row['revenue']:7.3f} "
              f"{row['penalty']:7.3f} {row['energy']:7.3f} {row['margin']:7.3f} "
              f"{row['max_price']:11.2f}")
    print(f"Public margin (all four sites): {sum(r['margin'] for r in results):.4f} AUD")
