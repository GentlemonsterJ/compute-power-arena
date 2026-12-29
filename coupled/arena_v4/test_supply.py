"""Run with python -m unittest arena_v4.test_supply from the coupled environment."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from arena_v4 import supply
from execute import hardware, power_data
from gridbench import Grid


class TestMeter(unittest.TestCase):
    def setUp(self):
        self.hw = hardware("kestrel", 111)
        self.idle = np.zeros(4)
        self.full = self.hw[2] * 0.25

    def test_clock_and_input_validation(self):
        s = supply.Supply(self.hw, 288)
        self.assertEqual(s.history(), ())
        s.forecast(-96)
        with self.assertRaises(ValueError):
            s.forecast(-95)
        for bad in ([1, 1, 1], [1, 1, np.nan, 1], -self.full, self.full + .01):
            with self.assertRaises(ValueError):
                s.settle(-96, bad)
        self.assertFalse(s.rows)
        s.settle(-96, self.idle)
        with self.assertRaises(ValueError):
            s.settle(-96, self.idle)
        with self.assertRaises(ValueError):
            s.settle(-94, self.idle)
        with self.assertRaises(TypeError):
            s.settle(-95.1, self.idle)
        self.assertEqual(len(s.rows), 1)
        self.assertEqual(s.rows[0]["closed_h"], -23.75)
        self.assertEqual(s.forecast(-95)[0][0], s.rows[0]["price1"])
        with self.assertRaises(IndexError):
            supply.Supply(self.hw, 0).settle(-1, self.idle)

    def test_partial_card_hour_and_negative_price(self):
        s = supply.Supply(self.hw, 0)
        with patch.object(supply, "power_data", return_value=np.array([[7200., -32.]])):
            np.testing.assert_allclose(s.forecast(0), supply.COLD_AUD_MWH, rtol=0, atol=1e-12)
            settled = s.settle(0, [.1, .01, 0, 0])
        expected = self.hw[0] + self.hw[1] * np.array([.4, .04, 0, 0])
        np.testing.assert_allclose(settled["mw"], expected)
        np.testing.assert_allclose(settled["price"], -32.)
        np.testing.assert_allclose(settled["bill"], -32. * expected * .25)
        self.assertEqual(s.rows[0]["backup_mw"], 0.)

    def test_price_feedback_and_detached_outputs(self):
        a, b = (supply.Supply(self.hw, 288, mode) for mode in ("live", "blind"))
        self.assertEqual(a.forecast(0), b.forecast(0))
        x, y = (s.settle(0, self.full) for s in (a, b))
        for key in ("price", "mw", "bill"):
            np.testing.assert_array_equal(x[key], y[key])
        self.assertGreater(a.rows[0]["shared_mw"], 0.)
        self.assertLessEqual(a.rows[0]["max_line_pct"], 100. + 1e-9)
        self.assertGreater(a.rows[0]["pre_max_line_pct"], 100.)
        self.assertGreater(a.history()[-1][1][0], b.history()[-1][1][0])
        self.assertEqual(b.history()[-1][1][0], b.rows[0]["base_price"])
        fx, fy = a.forecast(1), b.forecast(1)
        self.assertEqual(np.shape(fx), (4, 96))
        np.testing.assert_allclose(np.array(fx)[:, :5:4]-np.array(fy)[:, :5:4],
                                   np.tile([180., 90.], (4, 1)))
        x["price"][:] = 0
        self.assertEqual(a.history()[0][1][0], a.rows[0]["price1"])
        with self.assertRaises(TypeError):
            a.history()[0][1][2] = -1
        with self.assertRaises(TypeError):
            fx[1][2] = -1

    def test_cross_site_price_effect(self):
        light = self.full * .59
        heavy = light.copy()
        heavy[2] = self.full[2] * .78
        live = [supply.Supply(self.hw, 288, "live") for _ in range(2)]
        forecasts = [s.forecast(0) for s in live]
        self.assertEqual(*forecasts)
        cheap, dear = (s.settle(0, load) for s, load in zip(live, [light, heavy]))
        self.assertEqual(cheap["mw"][0], dear["mw"][0])
        self.assertGreater(dear["bill"][0], cheap["bill"][0])
        self.assertGreater(live[1].forecast(1)[0][0], live[0].forecast(1)[0][0])
        blind = [supply.Supply(self.hw, 288, "blind") for _ in range(2)]
        for s, load in zip(blind, [light, heavy]):
            s.settle(0, load)
        self.assertEqual(blind[0].forecast(1), blind[1].forecast(1))

    def test_no_current_or_future_price_access(self):
        normal = power_data()
        shock = normal.copy()
        shock[288*4:, 1] += 900.
        def prefix(tape):
            with patch.object(supply, "power_data", return_value=tape):
                s = supply.Supply(self.hw, 288)
                before = s.forecast(-2)
                for k in (-2, -1):
                    s.settle(k, self.full)
                f = s.forecast(0)
                price = s.settle(0, self.idle)["price"]
                return (before, f), price, s.forecast(1)
        a, b = prefix(normal), prefix(shock)
        self.assertEqual(a[0], b[0])
        np.testing.assert_allclose(b[1]-a[1], 900.)
        np.testing.assert_allclose(np.subtract(b[2], a[2])[:, 0], 900.)

    def test_sequential_meter_matches_batch(self):
        rng = np.random.default_rng(235)
        for ds, offset, cap in [("kestrel", 288, 111), ("kestrel", 552, 110),
                                ("alibaba", 1320, 7), ("alibaba", 2160, 8)]:
            hw = hardware(ds, cap)
            s = supply.Supply(hw, offset)
            busy = rng.uniform(size=(112, 4)) * hw[2] * .25
            load = hw[0] + hw[1] * busy * 4
            d, p = power_data()[offset*4-96:offset*4+16].T
            ref = Grid(*hw).clear(load, d, p)
            observed = [s.settle(k-96, b) for k, b in enumerate(busy)]
            self.assertEqual(len(s.history()), 96)
            self.assertEqual(s.history()[0][0], -80)
            self.assertEqual(s.history()[-1][0], 15)
            np.testing.assert_allclose([r["price"] for r in observed], ref["price"], atol=1e-9)
            np.testing.assert_allclose([r["bill"] for r in observed], ref["price"]*load*.25)
            for row in s.rows:
                self.assertLess(abs(row["balance_mw"]), 1e-12)
                self.assertGreaterEqual(min(row[f"net_mw{i}"] for i in range(1, 5)), -1e-12)

    def test_archived_meter_equivalence(self):
        # Reference load curves are only for meter regression in this test.
        # No production policy or new experiment reuses archived decisions.
        root = Path(__file__).resolve().parents[1] / "benchmark_v2" / "runs"
        for ds, offset, cap in [("kestrel", 288, 111), ("kestrel", 552, 110),
                                ("alibaba", 1320, 7), ("alibaba", 2160, 8)]:
            archive = root / f"{ds}_{offset}" / "101" / "P2P-CSM" / "meter.npz"
            s = supply.Supply(hardware(ds, cap), offset)
            with np.load(archive) as sample:
                actual = [s.settle(i, row * .25) for i, row in enumerate(sample["occupancy"])]
                self.assertEqual(len(actual), 1440)
                p, mw = sample["price"], sample["meter_mw"]
                np.testing.assert_allclose([r["mw"] for r in actual], mw, rtol=0, atol=1e-12)
                np.testing.assert_allclose([r["price"] for r in actual], p, rtol=0, atol=1e-9)
                np.testing.assert_allclose([r["bill"] for r in actual], p*mw*.25, rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
