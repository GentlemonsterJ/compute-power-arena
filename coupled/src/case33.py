import json
from pathlib import Path

import numpy as np

from .grid import C, Radial
from .ndane import Cumulative, central, coordinate, pot, solve

P = C["native33"]


def server_domain():
    rng = np.random.default_rng(P["seed"])

    def draw(mean, cv=P["heterogeneity"]):
        return rng.normal(mean, cv * mean, (P["servers"], 3)).clip(0.8 * mean, 1.2 * mean)

    idle = draw(P["idle"])
    peak = draw(P["peak"])
    cap = draw(P["capacity"])
    sla = draw(P["response_min"])
    minimum = draw(P["min_completion"], 0.1)
    h = np.arange(24)
    pattern = (1 + (P["ratio"] - 1) * np.sin(h * np.pi / 24) ** 2) * 2 / (1 + P["ratio"])
    demand = (
        P["arrive"]
        * pattern[:, None, None]
        * rng.uniform(1 - P["variation"], 1 + P["variation"], (24, *cap.shape))
    )
    idleP = np.broadcast_to(idle.sum(0) * P["pue"] / 1000, (24, 3))
    full = np.broadcast_to(peak.sum(0) * P["pue"] / 1000, (24, 3))
    arrivals = demand / cap * (peak - idle) * P["pue"] / 1000
    energy = arrivals.sum(1)
    assert (idleP + energy <= full).all()
    # Aggregate flexible demand and quantize deadlines down to integer hours.
    due = np.zeros_like(energy)
    for t in range(24):
        due[t] += (arrivals[t] * minimum).sum(0)
        for d in [1, 2]:
            due[min(23, t + d)] += (arrivals[t] * (1 - minimum) * (np.floor(sla / 60) == d)).sum(0)
    return Cumulative(idleP + energy, idleP, full, (idleP + due).cumsum(0), (idleP + energy).cumsum(0))


def case(tag, original=False, **mods):
    g = Radial(3)
    base = np.array(g.cfg["base_kW"])[:, None] / 1000 * g.dist
    price = np.array(g.cfg["price"]) * 1000
    dom = server_domain()
    root = Path("results/native") / tag
    root.mkdir(exist_ok=True, parents=True)
    pars = {**C["nd"], **mods}
    r = solve(g, base, price, dom, params=pars, original=original, full=True)
    for k, (x, h, w, m, a, G) in enumerate(r.pop("path")):
        np.savez_compressed(root / f"{k:03d}.npz", x=x, steps=h, W=w, M=m, alpha=a, Gamma=G)
    x = r["x"]
    y = central(dom, r["a"], r["g"])

    def phi(v):
        return ((r["a"] + 0.5 * coordinate(r["a"] * 0, pot(r["g"]), v)) * v).sum()

    np.savez_compressed(root / "result.npz", **r, **vars(dom), qp=y, base=base, price=price)
    s = dict(
        status=r["converged"],
        outer=len(r["hist"]),
        max_error_MW=float(abs(x - y).max()),
        phi_gap=float(phi(x) - phi(y)),
        first=r["hist"][0].tolist(),
        last=r["hist"][-1].tolist(),
        cost=(r["lam"] * x).sum(0).tolist(),
        parameters=pars,
    )
    print(tag, s, flush=True)
    json.dump(s, open(root / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        case("nd33")
    elif sys.argv[1] == "image":
        case("nd33_image", True)
    elif sys.argv[1] == "table":
        case("nd33_table14", True, W=0.1, M=0)
    else:
        case("nd33_fast", alphaP=20)
