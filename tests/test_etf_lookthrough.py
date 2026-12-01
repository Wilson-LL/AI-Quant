"""Tests for the ETF look-through (descriptive context for a held ETF).

Never touches the network: every fetch is a stub, and the default
build_ranking path is asserted not to fetch at all.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "research"))
sys.path.insert(0, os.path.join(REPO, "tests"))

import etf_lookthrough as etl  # noqa: E402
import simplified_reports as sr  # noqa: E402
import universe_ranking as ur  # noqa: E402
from test_universe_ranking import CONFIGURED, DATE, make_root  # noqa: E402

ETF = "0056"            # an etf in SECTOR_MAP -> outside model scope
# hand-computable fixture over the make_root universe (20 names, blend
# 2.0 -> -2.0, rank 1..20; book holds 1101/1102/1103 at weight > 0)
WEIGHTS = [("1101", 50.0), ("1102", 30.0), ("1110", 15.0), ("9998", 5.0)]


def payload(trandate, weights=WEIGHTS, ticker=ETF):
    return {"PCF": {"markcd": ticker, "trandate": trandate,
                    "upddate": "stub"},
            "FundWeights": {"StockWeights": [
                {"code": c, "ename": c, "weights": w, "qty": 1}
                for c, w in weights]}}


def cache(root, trandate, weights=WEIGHTS):
    d = os.path.join(root, etl.CACHE_DIRNAME, ETF)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, trandate + ".json"), "w",
              encoding="utf-8") as f:
        json.dump(payload(trandate, weights), f)


def never(*a, **k):
    raise AssertionError("network fetch attempted")


class TestParse(unittest.TestCase):

    def test_valid_payload(self):
        p = etl.parse_pcf(payload("20260213"), ETF)
        self.assertEqual(p["trandate"], pd.Timestamp("2026-02-13"))
        self.assertEqual(len(p["weights"]), 4)
        self.assertAlmostEqual(p["stock_weight_pct"], 100.0)

    def test_rejects_implausible_payloads(self):
        bad = [payload("20260213", ticker="0050"),          # other ETF
               payload("2026-02-13"),                       # bad date
               payload("20260213", [("1101", 30.0)]),       # sums to 30%
               payload("20260213", [("1101", 60.0), ("1101", 39.0)]),
               payload("20260213", [("1101", 120.0)]),
               {"PCF": {"markcd": ETF, "trandate": "20260213"}}]
        for raw in bad:
            with self.assertRaises(etl.PCFError):
                etl.parse_pcf(raw, ETF)


class TestLoadPcf(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="etl_")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_never_uses_a_trandate_after_the_signal_date(self):
        """`date` is the ANNOUNCEMENT date and the payload's trandate the
        business day before; selection follows the returned trandate."""
        calls = []

        def fetch(ticker, ann):
            calls.append(ann)
            return payload("20260217" if ann == "" else "20260212")
        pcf, _ = etl.load_pcf(ETF, DATE, self.root, fetch=True,
                              fetch_fn=fetch)
        self.assertEqual(calls, ["", "20260213"])
        self.assertEqual(pcf["trandate"], pd.Timestamp("2026-02-12"))
        # the newer one is kept for later dates, never used for this one
        self.assertIn(pd.Timestamp("2026-02-17"),
                      etl.cached_trandates(ETF, self.root))

    def test_exact_cached_date_does_not_fetch(self):
        cache(self.root, "20260213")
        pcf, _ = etl.load_pcf(ETF, DATE, self.root, fetch=True,
                              fetch_fn=never)
        self.assertEqual(pcf["trandate"], pd.Timestamp(DATE))

    def test_failed_fetch_falls_back_to_cache(self):
        cache(self.root, "20260211")

        def down(ticker, ann):
            raise ConnectionError("dns")
        pcf, note = etl.load_pcf(ETF, DATE, self.root, fetch=True,
                                 fetch_fn=down)
        self.assertEqual(pcf["trandate"], pd.Timestamp("2026-02-11"))
        self.assertIn("ConnectionError", note)

    def test_invalid_payload_is_never_cached(self):
        def broken(ticker, ann):
            return payload("20260213", [("1101", 10.0)])
        pcf, _ = etl.load_pcf(ETF, DATE, self.root, fetch=True,
                              fetch_fn=broken)
        self.assertIsNone(pcf)
        self.assertEqual(etl.cached_trandates(ETF, self.root), [])


class TestLookthrough(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="etl_lt_")
        make_root(cls.tmp, holdings=False)
        pt = os.path.join(cls.tmp, "reports", "paper_trading")
        cls.scores = pd.read_csv(os.path.join(
            pt, f"{DATE}_blend50_universe_scores.csv"), dtype={"symbol": str})
        cls.book = {"1101", "1102", "1103"}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _lt(self, trandate, weights=WEIGHTS):
        root = tempfile.mkdtemp(prefix="etl_c_", dir=self.tmp)
        cache(root, trandate, weights)
        return etl.lookthrough(ETF, DATE, self.scores, self.book, root=root)

    def test_weighted_numbers(self):
        lt = self._lt("20260213")
        s = self.scores.set_index("symbol")["blend_score"]
        exp = (50 * s["1101"] + 30 * s["1102"] + 15 * s["1110"]) / 95
        self.assertEqual(lt["status"], "OK")
        self.assertEqual((lt["n_covered"], lt["n_constituents"]), (3, 4))
        self.assertAlmostEqual(lt["covered_pct"], 95.0)
        self.assertAlmostEqual(lt["weighted_score"], round(exp, 4))
        # rank / n with n = 20: (50*1 + 30*2 + 15*10) / 20 / 95
        self.assertAlmostEqual(lt["weighted_rank_pct"], round(13 / 95, 4))
        self.assertAlmostEqual(lt["in_book_pct"], 80.0)
        self.assertEqual(lt["uncovered"], [("9998", 5.0)])
        self.assertEqual(lt["top"][0], {"symbol": "1101", "weight_pct": 50.0,
                                        "rank": 1, "in_book": True})
        self.assertIsNone(lt["top"][3]["rank"])     # 9998 not in the model

    def test_stale_weights_are_not_shown(self):
        lt = self._lt("20251201")
        self.assertEqual(lt["status"], "STALE_WEIGHTS")
        self.assertNotIn("weighted_score", lt)

    def test_low_coverage_is_not_shown(self):
        lt = self._lt("20260213", [("1101", 20.0), ("9998", 79.0)])
        self.assertEqual(lt["status"], "LOW_COVERAGE")
        self.assertNotIn("weighted_score", lt)

    def test_no_pcf(self):
        lt = etl.lookthrough(ETF, DATE, self.scores, self.book,
                             root=tempfile.mkdtemp(dir=self.tmp))
        self.assertEqual(lt["status"], "NO_PCF")

    def test_note_says_not_a_signal_and_carries_no_strength_band(self):
        note = etl.short_note(self._lt("20260213"))
        self.assertIn("非買賣訊號", note)
        self.assertIn("1101", note)
        for band in ur.ZH_STRENGTH.values():
            if band not in ("", "—"):
                self.assertNotIn(f"（{band}）", note)
        self.assertEqual(etl.short_note({"status": "NO_PCF"}), "")


class TestRankingIntegration(unittest.TestCase):
    """The look-through is descriptive: it must not move a single
    rank, action, tier or reason, and it must not fetch by default."""

    HOLD = ("symbol,side,shares,avg_cost,current_price,current_value,"
            "account,notes\n"
            f"{ETF},LONG,1000,30,30,30000,a,\n"
            "1102,LONG,1000,60,60,60000,a,\n")

    def _build(self, with_pcf):
        tmp = tempfile.mkdtemp(prefix="etl_rank_")
        self.addCleanup(shutil.rmtree, tmp, True)
        make_root(tmp, holdings=False)
        hp = os.path.join(tmp, "my_holdings.csv")
        with open(hp, "w", encoding="utf-8") as f:
            f.write(self.HOLD)
        if with_pcf:
            cache(tmp, "20260213")
        out = os.path.join(tmp, "reports", "user_actions")
        # count calls rather than raise: load_pcf swallows fetch errors by
        # design, so a raising stub alone could never fail this test
        with mock.patch.object(etl, "fetch_raw", side_effect=never) as f:
            df, meta = ur.build_ranking(tmp, holdings_path=hp, asof=DATE,
                                        out_dir=out, configured=CONFIGURED)
        self.assertEqual(f.call_count, 0, "build_ranking fetched by default")
        return df, meta, out

    def test_descriptive_only_and_offline_by_default(self):
        d0, _, _ = self._build(with_pcf=False)
        d1, meta, out = self._build(with_pcf=True)
        r0 = d0.set_index("symbol").loc[ETF]
        r1 = d1.set_index("symbol").loc[ETF]
        self.assertEqual(r0["lookthrough_status"], "NO_PCF")
        self.assertEqual(r1["lookthrough_status"], "OK")
        for r in (r0, r1):
            self.assertEqual(r["user_action"], "NO_MODEL_OPINION")
        cols = [c for c in d0.columns if c not in ur.LOOKTHROUGH_COLS]
        pd.testing.assert_frame_equal(d0[cols], d1[cols])
        self.assertEqual(meta["lookthrough"][ETF]["status"], "OK")
        with open(os.path.join(out, "latest_universe_ranking.md"),
                  encoding="utf-8") as f:
            self.assertIn("## ETF 成分股透視", f.read())

    def test_summary_note_only_for_the_same_signal_date(self):
        _, _, out = self._build(with_pcf=True)
        notes = sr.lookthrough_notes(out, DATE)
        self.assertIn(ETF, notes)
        self.assertIn("非買賣訊號", notes[ETF])
        self.assertEqual(sr.lookthrough_notes(out, "2026-02-12"), {})
        self.assertEqual(sr.lookthrough_notes(out, None), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
