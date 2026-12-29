"""Behavior checks for the synthetic example."""
import unittest

if __package__:
    from .public_auction import simulate
else:
    from public_auction import simulate


class PublicMarketTests(unittest.TestCase):
    def test_first_price_capacity_and_settlement(self):
        rows = simulate()
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows, simulate())
        for row in rows:
            if row["winner"] is None:
                self.assertEqual(row["margin"], 0)
                continue
            self.assertEqual(row["revenue"], min(row["bids"].values()))  # one contracted GPU-hour
            self.assertEqual(row["revenue"], row["bids"][row["winner"]])
            self.assertAlmostEqual(row["margin"], row["revenue"]-row["penalty"]-row["energy"])
        self.assertEqual(rows[2]["participants"], 0)
        self.assertIsNone(rows[2]["winner"])
        self.assertEqual(rows[5]["participants"], 1)
        self.assertEqual(rows[5]["winner"], 3)  # indices 0..3
        self.assertAlmostEqual(rows[5]["penalty"], rows[5]["revenue"]*0.25*0.5)

    def test_dispatch(self):
        rows = simulate()
        self.assertLess(max(r["balance_error"] for r in rows), 1e-8)
        self.assertLessEqual(max(r["max_loading"] for r in rows), 1+1e-8)
        self.assertEqual(rows[0]["backup_mwh"], 0.)
        self.assertGreater(rows[1]["backup_mwh"], 0.)
        self.assertGreater(rows[1]["max_price"], rows[0]["max_price"])

    def test_duration_revealed_only_after_award(self):
        cases = [1]*8
        cases[0] = 1.25
        expected, changed = simulate()[0], simulate(runtimes=cases)[0]
        for key in ("bids", "winner", "revenue"):
            self.assertEqual(expected[key], changed[key])
        self.assertGreater(changed["penalty"], expected["penalty"])
        self.assertGreater(changed["energy"], expected["energy"])


if __name__ == "__main__":
    unittest.main()
