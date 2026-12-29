import numpy as np

from src.market import (
    C,
    Dispatch,
    Pairs,
    Radial,
    Transmission,
    day,
    matrix,
    run,
    scalar,
    solve,
    taking,
)
from src.ndane import central, coordinate, gs
from src.p2p import bounds
from src.workload import divide, scenario, spread


def test_two_agents():
    dom = Pairs(np.array([[1.0, 1], [0, 0]]), np.ones((1, 2)))
    a = np.array([[1.0, 1.0], [2.0, 2.0]])
    G = np.tile([[2.0, 1], [1.0, 2]], (2, 1, 1))
    x, h = gs(dom, a, G)
    assert np.allclose(x, [[0.6, 0.6], [0.4, 0.4]], atol=1e-7)
    assert np.allclose(coordinate(a, G, x), [[2.8, 2.8], [3.2, 3.2]])
    assert abs(x - central(dom, a, G)).max() < 1e-6
    assert not np.allclose(x, taking(dom, a))
    assert h[-1] < 1e-6


def test_lines():
    g = Radial()
    assert np.all(g.limits > 0) and g.limits[0] == 4.8
    b = np.zeros((2, 33))
    x = np.ones((2, 4)) * 0.1
    w = np.full((2, 32), 0.1)
    m = np.full((2, 33), 0.4)
    a, G = g.params(b, np.ones(2), w, m)
    y = coordinate(a, G, x)
    assert (np.linalg.eigvalsh(G) > 0).all()
    x[0, 0] += 0.2
    assert coordinate(a, G, x)[0, 1] > y[0, 1]
    assert np.allclose(g.nodal(b, x, np.ones(2), w, m)[:, g.b], coordinate(a, G, x))
    assert np.allclose(g.network(b, x)[0][:, 0], x.sum(1))


def congestion():
    g = Radial()
    # Isolate a binding feeder rating and a movable load under a small price spread.
    b = np.zeros((2, 33))
    b[:, 1] = [4.5, 3.0]
    dom = Pairs(np.array([[0.2] * 4, [0.0] * 4]), np.array([[0.2] * 4]))
    return g, b, dom, solve(g, b, np.array([1.0, 1.02]), dom, full=True)


def test_congestion_weights():
    g, b, dom, r = congestion()
    assert r["converged"] and r["w"][0, 0] > 1e-10
    assert r["hist"][0, 3] > 0.49 and r["hist"][-1, 3] < 0.001
    assert np.allclose(r["x"], central(dom, r["a"], r["g"]), atol=5e-6)
    assert not np.allclose(taking(dom, np.array([[1.0] * 4, [1.02] * 4])), r["x"])
    m = solve(g, b, np.array([1.0, 1.02]), dom, params={**C["nd"], "outer_max": 1})
    assert not m["converged"]


def test_lmp():
    t = Transmission()
    x = np.ones((1, 4))
    b = t.dist[None] * 158
    gen, f, p = t.opf(b, x)
    assert np.max(abs(f) / t.limits) <= 1 + 1e-6
    cost = lambda y: np.sum(y * y * t.cost[:, 0] + y * t.cost[:, 1])
    for i in range(4):
        step = 1e-5
        nxt = t.opf(b, x + np.eye(4)[i] * step)[0]
        assert abs((cost(nxt) - cost(gen)) / step - p[0, t.b[i]]) < 0.0001
    A = np.eye(30)[t.edges[:, 0] - 1] - np.eye(30)[t.edges[:, 1] - 1]
    assert np.allclose(f @ A, gen @ np.eye(30)[t.gb] - b - x @ np.eye(30)[t.b])


def test_admm_both_kernels():
    d = np.array([[16.0, 7, 3, 1], [12, 8, 7, 5]])
    args = (
        d,
        np.full(4, 10.0),
        d * 0,
        d * 0.6,
        d + 98,
        np.array([0.0007, 0.0004, 0.0005, 0.0003]),
        np.ones(4),
    )
    r = scalar(*args)
    orig = scalar(*args, full=True)
    ref = scalar(*args, central=True)
    assert r["ok"] and r["gap"] < 0.0003
    assert np.allclose(r["w"], ref["w"], atol=0.0003)
    assert np.allclose(r["hist"], orig["hist"])
    assert np.allclose(r["p"], orig["p"])
    m = matrix(r["w"])
    assert m.max() > 0 and np.max(r["x"]) <= 10 + 1e-9
    assert np.allclose(m, -m.transpose(0, 2, 1))
    assert np.allclose(matrix(r["w"] * r["p"]).sum((1, 2)), 0)
    assert np.allclose(
        bounds(np.array([1.0, 3.0]), np.array([5.0, 0]), np.array([4.0, 0.0])), [[3, 0], [5, 1.5]]
    )


def test_execution_and_no_leak():
    s = scenario("kestrel", 101, "B", 0.75)
    e = Dispatch(s)
    a = day(
        Transmission(),
        "S4",
        s.prior[:24],
        e.booked(0),
        s.cap,
        s.idle,
        s.beta,
        np.zeros((24, 30)) + 3,
        s.forecast_price[:24],
        np.ones(4),
    )
    e.allocate(0, a)
    idx = np.where(s.arr < 24)[0]
    s.runtime *= 20
    y = Dispatch(s)
    y.allocate(0, a)
    assert np.array_equal(e.ready_at[idx], y.ready_at[idx])
    assert np.array_equal(e.execute[idx], y.execute[idx])
    np.testing.assert_allclose(spread(np.array([0.25, 1.1]), np.array([1.75, 1.2]), 2), [0.75, 0.85])
    assert np.isnan(divide(0, 0))


def test_end_to_end():
    s = scenario("kestrel", 101, "B", 0.75)
    r, dc, j, a, _ = run(s, "S4")
    assert r["traded"] > 0
    assert len(j) == 9868 and j.id.is_unique and np.all(j.worked <= j.actual_reference + 1e-8)
    assert np.all(j.fine[~j.completed] == s.dead[~j.completed])
    assert np.allclose(
        dc.profit.sum(), j.revenue.sum() - j.fine.sum() - j.external.sum() - r["electricity"]
    )
    assert np.allclose(j.delivered.sum(), s.runtime[j.on_time].sum())
    assert np.allclose(dc.buy_h.sum(), dc.sell_h.sum())
    assert np.allclose(a["busy"].sum(), j.worked.sum())
    assert (j.start.dropna() >= j.arrival[j.start.notna()]).all()
    assert np.allclose(a["actual_rate"], run(s, "S4")[3]["actual_rate"])


def test_author_image_and_requested_updates():
    g, b, dom, r = congestion()
    z = solve(g, b, np.array([1.0, 1.02]), dom, original=True)
    # Figure uses the largest daily excess, so weights remain shared across hours.
    assert np.allclose(z["w"][0], z["w"][1])
    assert r["w"][0, 0] > r["w"][1, 0]
    assert np.all(r["m"] >= C["nd"]["M"])
    assert np.all(r["w"][:, 1:] == 1e-10)


def test_vary_hidden_durations_after_submission():
    s = scenario("alibaba", 101, "B", 0.75)
    d = Dispatch(s)
    first = np.zeros((24, 6))
    p = dict(w=first.copy(), p=first + 2, delay=np.zeros((24, 4)))
    p["w"][:, 0] = 5.0
    p["w"][:, 1] = 2.0
    p["w"][:, 2] = 1.0
    ids = np.where(s.arr < 24)[0]
    d.allocate(0, p)
    assert (s.owner[ids] != d.execute[ids]).any()
    s.runtime *= 15.0
    alt = Dispatch(s)
    alt.allocate(0, p)
    assert np.array_equal(d.execute, alt.execute)
    assert np.allclose(d.ready_at, alt.ready_at)
    assert np.allclose(d.rate, alt.rate)
    assert not np.shares_memory(s.runtime, s.pred)


def test_unfinished_and_deadline_charges():
    s = scenario("kestrel", 102, "B", 0.75)
    d = Dispatch(s)
    # All other orders are left unstarted at the horizon.
    d.start[:3] = s.arr[:3]
    d.end[0] = s.due[0]
    d.end[1] = (s.due[1] + s.deadline[1]) / 2
    d.end[2] = s.deadline[2] + 1
    _, j = d.ledger()
    assert j.fine[0] == 0
    assert np.isclose(j.fine[1], (s.fine0[1] + s.fine1[1]) / 2)
    np.testing.assert_allclose(j.fine[2:], s.dead[2:])
    assert j.delivered[1:].sum() == 0


def test_uniform_price_and_symmetric_limits():
    s = scenario("alibaba", 102, "D", 0.9)
    results, centers, j, x, q = run(s, "S2")
    assert np.allclose(x["actual_rate"], s.rrp[:, None])
    assert (x["assigned"].sum(axis=(1, 2)) >= 0).all()
    booked = np.maximum(0, matrix(x["w"])).reshape(-1, 24, 4, 4).cumsum(1)
    used = x["assigned"].reshape(-1, 24, 4, 4).cumsum(1)
    assert (booked + 1e-8 >= used).all()
    assert np.max(abs(x["w"])) <= C["admm"]["edge_cap"] + 1e-8
    assert np.allclose(centers.buy_h.sum(), centers.sell_h.sum())


def test_daily_information_boundary():
    s = scenario("kestrel", 104, "C", 0.9)
    assert s.prior[:24].sum() == 0 and np.all(s.forecast_price[:24] == C["cold_rrp"])
    np.testing.assert_allclose(s.forecast_price[24:], s.rrp[:-24])
    t = 48
    for k in range(4):
        known = (s.arr < t) & (s.owner == k)
        assert abs(s.prior[t : t + 24, k, 0].sum() - s.pred[known].sum() / 2) < 1e-6
    e = Dispatch(s)
    e.running[0] = [(1e6, 0)]
    e.start[0] = 0.0
    registered = e.booked(1)
    e.running[0] = [(1e3, 0)]
    s.runtime[0] *= 100
    assert np.array_equal(registered, e.booked(1))
