"""Resolve nearly flat directions in the three-centre fixture on its primary LP optimal face."""

import json

import numpy as np
from scipy.optimize import linprog

from .case33 import server_domain
from .grid import Radial, qp
from .ndane import central, coordinate, gs, pot


class OptimalFace:
    def __init__(self, dom, price):
        self.dom = dom
        self.x0 = dom.x0
        self.rows = []
        for i in range(3):
            A, l, u = dom.constraints(i)
            r = linprog(price, np.vstack([A, -A]), np.r_[u, -l], method="highs")
            assert r.success
            self.rows.append((np.vstack([A, price / 100]), np.r_[l, r.fun / 100], np.r_[u, r.fun / 100]))

    def constraints(self, i):
        return self.rows[i]

    def response(self, i, linear, quad):
        return qp(np.diag(quad), linear, *self.constraints(i)).x


def main():
    g = Radial(3)
    dom = server_domain()
    base = np.array(g.cfg["base_kW"])[:, None] * g.dist / 1000
    price = np.array(g.cfg["price"]) * 1000
    face = OptimalFace(dom, price)
    a, G = g.params(base, price * 0, np.ones((24, 32)), np.ones((24, 33)))
    x, h = gs(face, a, G)
    y = central(face, a, G)
    # Frank-Wolfe gap against the full, original polytope bounds unilateral improvements.
    grad = price[:, None] + coordinate(a, pot(G), x) * 1e-10
    gaps = []
    for i in range(3):
        A, l, u = dom.constraints(i)
        r = linprog(grad[:, i], np.vstack([A, -A]), np.r_[u, -l], method="highs")
        assert r.success
        gaps.append(float(grad[:, i] @ x[:, i] - r.fun))
    out = dict(
        gap=float(abs(x - y).max()), res=float(h[-1]), max_linear_improvement=gaps, iterations=len(h)
    )
    print(out)
    json.dump(out, open("results/native/ties.json", "w"), indent=2)
    np.savez_compressed("results/native/ties.npz", gs=x, central=y, steps=h)


if __name__ == "__main__":
    main()
