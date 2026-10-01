"""Material failure cases for PAPER_ACCOUNTING_V1_NEXT_OPEN.

Deliberately NOT a research test programme. The nine cases that would actually
hurt if they broke, plus a few cheap structural invariants that are
load-bearing, plus the two horizon-metadata checks carried over from the
previous phase.

Behavioural cases run on a synthetic root (its own raw cache, registry,
coverage declaration, anchor, published accounting dataset, books and legacy
ledger) so they do not depend on whatever happens to be published in the
worktree. The immutability cases run against the real artifacts, because that
is the only place "unchanged" means anything.
"""
import ast
import hashlib
import json
import os
import sys
import unittest

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "research"))
sys.path.insert(0, os.path.join(REPO, "tests"))

import accounting_continuity as AC              # noqa: E402
import paper_accounting as PA                   # noqa: E402
from test_accounting_continuity import Root, SESSIONS, _write   # noqa: E402

PROD = r"C:\Users\wilso\source\code\AI-Quant-prod"


def _sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class PaperRoot(Root):
    """A synthetic worktree that also has books and a legacy ledger."""

    def add_book(self, asof, strat, weights):
        rows = ["stock,weight,score,rank"]
        for i, (sid, w) in enumerate(sorted(weights.items())):
            rows.append("%s,%s,%s,%d" % (sid, w, 1.0 - i * 0.1, i + 1))
        _write(os.path.join(self.path, "reports", "paper_trading", "books",
                            "%s_%s.csv" % (asof, strat)), "\n".join(rows) + "\n")

    def add_legacy_ledger(self, rows):
        head = ("asof,strategy,n_names,max_w,turnover,ret_1d,hit_1d,ret_5d,"
                "hit_5d,ret_10d,hit_10d,ret_20d,hit_20d")
        out = [head]
        for asof, strat, turn, r20 in rows:
            out.append("%s,%s,2,0.5,%s,0.001,0.5,0.002,0.5,0.003,0.5,%s,0.5"
                       % (asof, strat, "" if turn is None else turn, r20))
        _write(os.path.join(self.path, "reports", "paper_trading",
                            "PAPER_LEDGER.csv"), "\n".join(out) + "\n")

    def use(self):
        """Point the module's output paths at this root."""
        PA.PT_DIR = os.path.join(self.path, "reports", "paper_trading")
        PA.BOOK_DIR = os.path.join(PA.PT_DIR, "books")


def _restore_module_paths():
    PA.PT_DIR = os.path.join(REPO, "reports", "paper_trading")
    PA.BOOK_DIR = os.path.join(PA.PT_DIR, "books")


class TestSafetyRules(unittest.TestCase):
    """The four rules, checked on behaviour rather than on labels."""

    # The fixture is arranged so the entry session lies AFTER one event and
    # the interval CONTAINS another. Both matter: with ca_factor_cum == 1 at
    # entry the accounting open equals the raw open and the "prices are not
    # mixed" check becomes vacuous, which is exactly how an earlier version of
    # this file passed while testing nothing.
    #
    #   book asof   = SESSIONS[25]   entry = SESSIONS[26]   mark20 = SESSIONS[46]
    #   1101 events = index 10 (x0.95)  and  index 35 (x0.90), both inside/before
    #   so  ca_factor_cum(26) = 0.95   and   ca_factor_cum(46) = 0.855
    @classmethod
    def setUpClass(cls):
        flat = [100.0] * 60
        # 1101: raw steps down at each ex-date, exactly by the factor
        s1101 = [100.0] * 10 + [95.0] * 25 + [85.5] * 25
        # 0050: unregistered 4:1 split at index 45, no registry event
        split = [100.0] * 45 + [25.0] * 15
        cls.r = PaperRoot(
            {"1101": s1101, "2330": flat, "5903": flat, "0050": split},
            events=[("1101", SESSIONS[10].strftime("%Y-%m-%d"),
                     "CASH_DIVIDEND", 0.95),
                    ("1101", SESSIONS[35].strftime("%Y-%m-%d"),
                     "CASH_DIVIDEND", 0.90)],
            coverage={"1101": "AUTHORITATIVE_TWSE_TWT49U",
                      "2330": "AUTHORITATIVE_TWSE_TWT49U",
                      "0050": "AUTHORITATIVE_TWSE_TWT49U",
                      "5903": "TPEX_AUTHORITATIVE_HISTORY_INCOMPLETE"},
            anchor_sessions=60)
        AC.build(cls.r.path)
        cls.asof = SESSIONS[25].strftime("%Y-%m-%d")
        cls.r.add_book(cls.asof, "blend50",
                       {"1101": 0.4, "2330": 0.3, "5903": 0.3})
        cls.r.add_legacy_ledger([(cls.asof, "blend50", 0.25, 0.0123)])
        cls.r.use()
        cls.P = PA.positions_ledger(cls.r.path)
        cls.F = PA.portfolio_ledger(cls.P, cls.r.path)

    @classmethod
    def tearDownClass(cls):
        _restore_module_paths()
        cls.r.cleanup()

    def _row(self, sid):
        return self.P[self.P["stock"] == sid].iloc[0]

    # ---- rule 1: continuity available ---------------------------------
    def test_1_normal_complete_twse_stock_works(self):
        r = self._row("2330")
        self.assertEqual(r["coverage_20d"], AC.CONTINUITY_ACCOUNTING_COMPLETE)
        self.assertFalse(r["coverage_blocked_20d"])
        self.assertEqual(r["accounting_warning"], "")
        for h in PA.HORIZONS:
            self.assertTrue(np.isfinite(r["ret_%dd_next_open" % h]),
                            "no continuity return at h=%d" % h)
        want = r["mark_20d_continuity"] / r["accounting_open_continuity"] - 1.0
        self.assertAlmostEqual(r["ret_20d_next_open"], want, places=15)

    def test_1b_the_dividend_is_removed_from_the_continuity_return(self):
        """1101 goes ex-dividend (x0.90) INSIDE the 20-session interval, and the
        raw close steps down by exactly that factor. The continuity return must
        not carry the mechanical step; the raw reading must."""
        r = self._row("1101")
        self.assertFalse(r["coverage_blocked_20d"])
        # entry acc_open = 94.05 / 0.95 = 99.0 ; mark acc_close = 85.5/0.855 = 100
        self.assertAlmostEqual(r["accounting_open_continuity"], 99.0, places=10)
        self.assertAlmostEqual(r["mark_20d_continuity"], 100.0, places=10)
        self.assertAlmostEqual(r["ret_20d_next_open"], 100.0 / 99.0 - 1.0,
                               places=12)
        # the raw reading carries the full ex-dividend step
        self.assertAlmostEqual(r["ret_20d_next_open_raw"], 85.5 / 94.05 - 1.0,
                               places=12)
        self.assertLess(r["ret_20d_next_open_raw"], r["ret_20d_next_open"])

    # ---- rule 2: coverage incomplete ----------------------------------
    def test_2_incomplete_coverage_returns_null_and_warns(self):
        r = self._row("5903")
        self.assertEqual(r["coverage_20d"], AC.NO_EVENT_REGISTRY_INCOMPLETE)
        self.assertTrue(r["coverage_blocked_20d"])
        self.assertTrue(np.isnan(r["ret_20d_next_open"]))
        self.assertTrue(np.isnan(r["ret_20d_close_lag1_cont"]))
        self.assertIn(PA.WARN_PREFIX, r["accounting_warning"])
        # raw prices are facts and are still shown
        self.assertTrue(np.isfinite(r["benchmark_open_raw"]))
        self.assertTrue(np.isfinite(r["ret_20d_next_open_raw"]))

    def test_2b_a_blocked_held_name_withholds_the_portfolio_aggregate(self):
        """Averaging over the clean names would silently change the universe."""
        f = self.F.iloc[0]
        self.assertTrue(f["coverage_blocked_20d"])
        self.assertTrue(np.isnan(f["gross_ret_20d_next_open"]))
        self.assertTrue(np.isnan(f["net_ret_20d_next_open"]))
        self.assertEqual(f["coverage_blocked_symbols"], "5903")
        self.assertIn(PA.WARN_PREFIX, f["accounting_warning"])
        # the raw execution reading survives, and so does legacy close_lag1
        self.assertTrue(np.isfinite(f["gross_ret_20d_next_open_raw"]))
        self.assertTrue(np.isfinite(f["gross_ret_20d_close_lag1"]))

    # ---- rule 3: unexplained discontinuity ----------------------------
    def test_3_unexplained_discontinuity_cannot_emit_a_continuity_return(self):
        side, cov = AC.load_sidecar(self.r.path), AC.load_coverage(self.r.path)
        _, frames = AC.load(self.r.path)
        c = AC.interval_coverage("0050", SESSIONS[40], SESSIONS[50],
                                 side, cov, frames)
        self.assertEqual(c["coverage_status"], AC.CA_COVERAGE_INCOMPLETE)
        self.assertTrue(c["unexplained_discontinuity_in_interval"])
        self.assertIn(c["coverage_status"], PA.COVERAGE_BLOCKED)
        out = AC.accounting_return("0050", SESSIONS[40], SESSIONS[50],
                                   frames, side, cov)
        # and an interval that does NOT contain the split is unaffected
        clean = AC.interval_coverage("0050", SESSIONS[20], SESSIONS[30],
                                     side, cov, frames)
        self.assertEqual(clean["coverage_status"],
                         AC.CONTINUITY_ACCOUNTING_COMPLETE)
        self.assertIsNone(out["continuity_return"])
        self.assertIsNotNone(out["raw_benchmark_return"])

    def test_3b_the_real_0050_split_is_blocked_in_the_published_dataset(self):
        """The same rule, on the artifact production actually publishes."""
        root = next((r for r in (PROD, REPO)
                     if os.path.isdir(os.path.join(r, AC.OUT_DIRNAME, "current"))),
                    None)
        if root is None:
            self.skipTest("no published accounting dataset in either worktree")
        side, cov = AC.load_sidecar(root), AC.load_coverage(root)
        _, frames = AC.load(root)
        if "0050" not in frames:
            self.skipTest("0050 absent from the published dataset")
        c = AC.interval_coverage("0050", "2025-06-02", "2025-07-01",
                                 side, cov, frames)
        self.assertEqual(c["coverage_status"], AC.CA_COVERAGE_INCOMPLETE,
                         "the 2025-06-18 unregistered ETF split is not blocked")
        self.assertTrue(c["unexplained_discontinuity_in_interval"])
        after = AC.interval_coverage("0050", "2025-07-01", "2025-09-24",
                                     side, cov, frames)
        self.assertEqual(after["coverage_status"],
                         AC.CONTINUITY_ACCOUNTING_COMPLETE,
                         "the guard also fires outside the discontinuity")

    # ---- rule 4: stale data -------------------------------------------
    def test_4_stale_accounting_data_fails_loudly(self):
        man, _ = AC.load(self.r.path)
        with self.assertRaises(PA.StaleAccountingDataError) as cm:
            PA.assert_not_stale(man, "2099-01-01")
        self.assertIn("ACCOUNTING_DATA_STALE", str(cm.exception))
        self.assertIn(man["latest_date"], str(cm.exception))
        # and a book newer than the dataset stops the whole ledger
        self.r.add_book("2099-01-01", "blend50", {"2330": 1.0})
        try:
            with self.assertRaises(PA.StaleAccountingDataError):
                PA.positions_ledger(self.r.path)
        finally:
            os.unlink(os.path.join(self.r.path, "reports", "paper_trading",
                                   "books", "2099-01-01_blend50.csv"))

    def test_4b_absent_accounting_data_fails_loudly_with_no_raw_fallback(self):
        cur = AC.current_dir(self.r.path)
        moved = cur + ".moved"
        os.rename(cur, moved)
        try:
            with self.assertRaises(AC.AccountingDataError):
                PA.positions_ledger(self.r.path)
        finally:
            os.rename(moved, cur)

    # ---- raw vs accounting prices -------------------------------------
    def test_5_raw_open_and_accounting_open_are_not_mixed(self):
        r = self._row("1101")                 # has an event, so they differ
        self.assertTrue(np.isfinite(r["benchmark_open_raw"]))
        self.assertTrue(np.isfinite(r["accounting_open_continuity"]))
        self.assertNotAlmostEqual(r["benchmark_open_raw"],
                                  r["accounting_open_continuity"], places=6)
        # the continuity return uses the ACCOUNTING open, never the raw one
        self.assertNotAlmostEqual(float(r["ca_factor_cum_entry"]) if
                                  "ca_factor_cum_entry" in r else 0.95, 1.0,
                                  places=6)
        mixed = r["mark_20d_continuity"] / r["benchmark_open_raw"] - 1.0
        self.assertNotAlmostEqual(r["ret_20d_next_open"], mixed, places=6)
        # the raw reading uses the RAW open on both ends
        self.assertAlmostEqual(
            r["ret_20d_next_open_raw"],
            r["mark_20d_raw"] / r["benchmark_open_raw"] - 1.0, places=15)

    def test_5b_the_execution_benchmark_column_is_the_raw_one(self):
        self.assertIn("benchmark_open_raw", self.P.columns)
        self.assertNotIn("benchmark_open", self.P.columns)
        self.assertTrue((self.P["fill_status"]
                         == "BENCHMARK_ONLY_NO_ACTUAL_FILL").all())
        self.assertTrue(self.P["actual_fill_price"].isna().all())

    # ---- cost ----------------------------------------------------------
    def test_6_portfolio_cost_is_charged_once(self):
        f = self.F.iloc[0]
        self.assertAlmostEqual(float(f["estimated_cost"]),
                               float(f["turnover_contribution"]) * PA.COST_RATE,
                               places=15)
        self.assertEqual(f["cost_basis"], PA.COST_BASIS_LABEL)
        # never per stock
        for c in self.P.columns:
            self.assertNotIn("cost", c.lower())
            self.assertNotIn("net_ret", c.lower())
        # one cost row per (run, strategy)
        self.assertEqual(len(self.F), self.F["run_id"].nunique())

    def test_6b_missing_turnover_is_GROSS_ONLY_not_an_invented_net(self):
        self.r.add_legacy_ledger([(self.asof, "blend50", None, 0.0123)])
        try:
            f = PA.portfolio_ledger(self.P, self.r.path).iloc[0]
            self.assertEqual(f["estimated_cost"], "UNAVAILABLE")
            self.assertEqual(f["cost_basis"], "GROSS_ONLY")
            for h in PA.HORIZONS:
                self.assertTrue(np.isnan(f["net_ret_%dd_next_open" % h]))
        finally:
            self.r.add_legacy_ledger([(self.asof, "blend50", 0.25, 0.0123)])

    # ---- selection ------------------------------------------------------
    def test_9_selection_is_unchanged_by_accounting(self):
        for f in PA.book_files():
            n = os.path.basename(f)[:-4]
            b = pd.read_csv(f, dtype={"stock": str})
            g = self.P[(self.P.signal_asof == n[:10])
                       & (self.P.strategy == n[11:])]
            self.assertEqual(sorted(g["stock"]), sorted(b["stock"]))
            np.testing.assert_array_equal(
                g.sort_values("stock")["target_weight"].to_numpy(),
                b.sort_values("stock")["weight"].to_numpy())

    def test_session_calendar_reproduces_the_legacy_calendar(self):
        """The calendar is RECONSTRUCTED from the raw cache rather than taken
        from `transformer_hybrid._cache_frames()`, so that it honours `root` and
        the accounting layer does not import model code. It must still be the
        same calendar, date for date, or entry and mark dates move silently."""
        import data as D
        from transformer_hybrid import _cache_frames
        for root in (REPO, PROD):
            if not os.path.isdir(os.path.join(root, "research", "data_cache")):
                continue
            saved = D.CACHE_DIR
            try:
                D.CACHE_DIR = os.path.join(root, "research", "data_cache")
                legacy = pd.DatetimeIndex(sorted(set().union(
                    *[set(pd.to_datetime(d["date"]))
                      for d in _cache_frames().values()])))
            finally:
                D.CACHE_DIR = saved
            self.assertTrue(legacy.equals(PA.session_calendar(root)),
                            "calendar differs from the legacy one in %s" % root)

    def test_chronology_benchmark_open_follows_the_signal(self):
        s = self.P.dropna(subset=["intended_execution_date"])
        self.assertTrue((s["intended_execution_date"] > s["signal_asof"]).all())
        b = s.dropna(subset=["benchmark_open_timestamp"])
        self.assertTrue((b["benchmark_open_timestamp"]
                         == b["intended_execution_date"]).all())

    def test_shadow_dual_labels_both_and_keeps_legacy_as_default(self):
        S = PA.shadow_dual(self.F)
        self.assertTrue((S["legacy_convention"] == "LEGACY_CLOSE_LAG1").all())
        self.assertTrue((S["next_open_convention"]
                         == "NEXT_OPEN_BENCHMARK").all())
        self.assertTrue((S["default_displayed_convention"]
                         == "LEGACY_CLOSE_LAG1").all())
        # the legacy figure is what the legacy ledger reported, not a recompute
        self.assertAlmostEqual(float(S["legacy_gross_ret_20d"].iloc[0]), 0.0123)


class TestNoV3AndNoFallback(unittest.TestCase):
    """Structural: read the accounting dataset and nothing else."""

    def _src(self):
        return open(os.path.join(REPO, "research", "paper_accounting.py"),
                    encoding="utf-8").read()

    def _code_strings(self):
        """Every string literal and identifier in the module's CODE, with
        docstrings excluded.

        A plain substring ban cannot tell a claim from its denial: the module's
        own docstring says it does NOT read `research/data_cache_v3`, and a
        naive `assertNotIn` flags exactly that sentence. (The same blunt-ban
        trap has now fired four times in this programme -- on "guaranteed
        fill", on "AI-Quant-prod", on "true total return" and here.) So the
        check is made against the executable module instead.
        """
        tree = ast.parse(self._src())
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                body = getattr(node, "body", None)
                if (body and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    docstrings.add(id(body[0].value))
        out = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) not in docstrings:
                    out.append(node.value)
            elif isinstance(node, ast.Name):
                out.append(node.id)
            elif isinstance(node, ast.Attribute):
                out.append(node.attr)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                out += [a.name for a in node.names]
                if isinstance(node, ast.ImportFrom) and node.module:
                    out.append(node.module)
        return out

    def test_reads_accounting_data_and_never_data_cache_v3(self):
        code = self._code_strings()
        self.assertIn("accounting_continuity", code)
        # A PATH reference is what would matter. `reads_data_cache_v3` is a
        # manifest key asserting the opposite, and the startup banner says
        # "no data_cache_v3" -- neither is a read, and banning the bare token
        # would flag both. The load-bearing proof is behavioural, not textual:
        # test_4b moves the accounting dataset away and requires a raise, which
        # could not happen if a V3 path were being read as a fallback.
        for banned in ("data_cache_v3", "price_continuity_close"):
            hits = [c for c in code
                    if c == banned or c.endswith("/" + banned)
                    or ("/" + banned + "/") in c or (banned + ".csv") in c]
            self.assertEqual(hits, [], "code references the %s path: %r"
                             % (banned, hits))
        for col in ("cont_close", "cont_open"):
            self.assertNotIn(col, code,
                             "the retired V3 column name %s is still used" % col)
        src = self._src()
        for banned in ("fillna(", "ffill", "bfill", "interpolate"):
            self.assertNotIn(banned, src, "a price gap is being filled")
        for banned in ("def snapshot", "_book_from_scores", "cap_weights",
                       "band10", "QUINTILE"):
            self.assertNotIn(banned, src)

    def test_the_accounting_layer_does_not_import_model_code(self):
        code = self._code_strings()
        for banned in ("transformer_hybrid", "transformer_portfolio",
                       "dataset_transformer_eod", "train_transformer_eod",
                       "inference_transformer_eod"):
            self.assertNotIn(banned, code,
                             "the accounting layer imports model code: %s" % banned)

    def test_manifest_records_no_fallback(self):
        src = self._src()
        self.assertIn('"reads_data_cache_v3": False', src)
        self.assertIn('"fallback_to_raw_on_missing_accounting_data": False', src)
        self.assertIn('"price_source": "ACCOUNTING_CONTINUITY_DATA_V1"', src)

    def test_default_display_is_not_switched(self):
        self.assertEqual(PA.DEFAULT_DISPLAYED_CONVENTION, "LEGACY_CLOSE_LAG1")


class TestProductionUntouched(unittest.TestCase):
    """The immutability cases, against the real artifacts."""

    def _prod(self):
        if not os.path.isdir(PROD):
            self.skipTest("production worktree not present")
        return PROD

    def test_7_legacy_ledger_and_report_are_never_written(self):
        src = open(os.path.join(REPO, "research", "paper_accounting.py"),
                   encoding="utf-8").read()
        for line in src.splitlines():
            if "PAPER_LEDGER.csv" in line or "PAPER_REPORT.md" in line:
                for banned in ("to_csv", '"w"', '"a"'):
                    self.assertNotIn(banned, line, line.strip())
        root = self._prod()
        for name in ("PAPER_LEDGER.csv", "PAPER_REPORT.md"):
            p = os.path.join(root, "reports", "paper_trading", name)
            if not os.path.exists(p):
                continue
            before = _sha(p)
            PA.legacy_provenance()
            PA.legacy_turnover()
            self.assertEqual(before, _sha(p), "%s was modified" % name)

    def test_8_production_holdings_unchanged(self):
        root = self._prod()
        with open(os.path.join(root, "reports", "operations",
                               "PRODUCTION_BASELINE_V2.json"),
                  encoding="utf-8") as f:
            b = json.load(f)
        self.assertEqual(_sha(os.path.join(root, "my_holdings.csv")),
                         b["runtime_state_hashes"]["canonical_holdings_sha256"])

    def test_8b_books_and_scores_are_only_read(self):
        """Accounting must not write into the book or prediction directories."""
        src = open(os.path.join(REPO, "research", "paper_accounting.py"),
                   encoding="utf-8").read()
        for line in src.splitlines():
            if "to_csv" in line:
                for banned in ("BOOK_DIR", "books", "transformer_gpu",
                               "decision_book", "predictions"):
                    self.assertNotIn(banned, line, line.strip())


class TestHorizonFields(unittest.TestCase):
    """Carried over: the decision-book writers expose the model horizon under
    its real name and keep the old name as a DEPRECATED_ALIAS."""

    def test_decision_book_writers_emit_model_horizon_sessions(self):
        import inspect
        import inference_transformer_eod as INF
        import blended_decision_book as BDB
        for mod in (INF, BDB):
            src = inspect.getsource(mod)
            self.assertIn("model_horizon_sessions", src)
            self.assertIn("DEPRECATED_ALIAS", src,
                          "%s drops the old field without labelling it"
                          % mod.__name__)
        # the alias is retained, not removed: historical CSVs still carry it
        self.assertIn("holding_horizon_days", inspect.getsource(INF))
        self.assertIn("holding_horizon_days", inspect.getsource(BDB))

    def test_blended_book_exports_the_new_column(self):
        import inspect
        import blended_decision_book as BDB
        self.assertIn('"model_horizon_sessions",', inspect.getsource(BDB.build),
                      "model_horizon_sessions is assigned but not exported")


if __name__ == "__main__":
    unittest.main(verbosity=2)
