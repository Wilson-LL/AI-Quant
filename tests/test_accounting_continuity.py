"""Tests for ACCOUNTING_CONTINUITY_DATA_V1 (brief sections 12, 14-16, 20-22).

Most tests build a synthetic root: a tiny raw cache, a registry, a coverage
declaration and a PRODUCTION_BASELINE_V2.json anchor. The anchor is computed
with the real digest code, so the prefix-integrity tests exercise the same
semantics production uses rather than a stand-in.

The raw cache fixture is written the way `refresh_data.merge_missing_rows`
writes it -- header plus one line per session, existing lines byte-stable,
trailing newline -- because prefix reconstruction depends on exactly that
contract.
"""
import glob
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "research"))

import accounting_continuity as AC          # noqa: E402

SESSIONS = pd.bdate_range("2024-01-01", periods=60)


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def _cache_csv(path, closes, opens=None):
    """Raw cache CSV in the production shape: date,open,high,low,close,volume."""
    opens = opens if opens is not None else [c * 0.99 for c in closes]
    lines = ["date,open,high,low,close,volume"]
    for d, o, c in zip(SESSIONS[:len(closes)], opens, closes):
        lines.append("%s,%s,%s,%s,%s,%d"
                     % (d.strftime("%Y-%m-%d"), o, max(o, c) * 1.01,
                        min(o, c) * 0.99, c, 1000))
    _write(path, "\n".join(lines) + "\n")


class Root:
    """A synthetic worktree with a raw cache, registry, coverage and anchor."""

    def __init__(self, closes_by_symbol, events=(), coverage=None,
                 anchor_sessions=None):
        self.path = tempfile.mkdtemp(prefix="acc_root_")
        for sid, closes in closes_by_symbol.items():
            _cache_csv(os.path.join(self.path, "research", "data_cache",
                                    "%s.csv" % sid), closes)
        self.write_registry(events)
        self.write_coverage(coverage or {s: "AUTHORITATIVE_TWSE_TWT49U"
                                         for s in closes_by_symbol})
        if anchor_sessions is not None:
            self.write_anchor(anchor_sessions)

    # -- inputs ----------------------------------------------------------
    def write_registry(self, events):
        cols = ("market,symbol,event_date,event_class,cash_dividend,"
                "stock_dividend_ratio,rights_ratio,capital_reduction_ratio,"
                "official_pre_event_close,official_reference_price,"
                "adjustment_factor,adjustment_semantics,source_authority,"
                "source_dataset,source_record_key,retrieved_at,"
                "accounting_status,derived_from,derived_from_sha256,"
                "upstream_authoritative_sha256")
        lines = [cols]
        for sid, date, klass, factor in events:
            status = ("ECONOMIC_ACCOUNTING_COMPLETE" if klass == "CASH_DIVIDEND"
                      else "ECONOMIC_ACCOUNTING_INCOMPLETE")
            lines.append("TWSE,%s,%s,%s,,,,,100,%s,%s,ref/pre,TWSE,TEST,k,"
                         "2026-01-01,%s,test,0,0"
                         % (sid, date, klass, 100 * factor, factor, status))
        _write(os.path.join(self.path, AC.SIDECAR_NAME), "\n".join(lines) + "\n")

    def write_coverage(self, cov):
        lines = ["symbol,market,ca_registry_coverage,registry_event_count,"
                 "coverage_reason,declared_at,source"]
        for sid, c in sorted(cov.items()):
            mkt = "TPEX" if c != "AUTHORITATIVE_TWSE_TWT49U" else "TWSE"
            lines.append("%s,%s,%s,0,test,2026-01-01,test" % (sid, mkt, c))
        _write(os.path.join(self.path, AC.COVERAGE_NAME), "\n".join(lines) + "\n")

    def write_anchor(self, n_sessions):
        """Anchor computed from the cache TRUNCATED to n_sessions, using the
        real digest code -- so it is a genuine historical anchor."""
        asof = SESSIONS[n_sessions - 1].strftime("%Y-%m-%d")
        items = []
        rows = 0
        for p in sorted(glob.glob(os.path.join(self.path, "research",
                                               "data_cache", "*.csv"))):
            raw = open(p, "rb").read()
            pre = AC._prefix_bytes(raw, asof)
            items.append((os.path.basename(p)[:-4], pre))
            rows += len([l for l in pre.split(b"\n")[1:] if l])
        _write(os.path.join(self.path, AC.ANCHOR_NAME), json.dumps({
            "baseline": "PRODUCTION_BASELINE_V2",
            "frozen_at": "2026-01-01T00:00:00+08:00",
            "main_commit": "deadbeef" * 5,
            "data": {
                "production_cache_aggregate_sha256": AC._cache_digest(items),
                "production_cache_latest_date": asof,
                "production_cache_rows": rows,
                "production_cache_files": len(items),
            },
        }, indent=1))

    # -- mutation --------------------------------------------------------
    def append_sessions(self, sid, closes):
        """Append later sessions the way the nightly writer does: existing
        lines untouched, new lines added at the end."""
        p = os.path.join(self.path, "research", "data_cache", "%s.csv" % sid)
        raw = open(p, "rb").read()
        n = len([l for l in raw.split(b"\n")[1:] if l])
        extra = []
        for i, c in enumerate(closes):
            d = SESSIONS[n + i]
            extra.append("%s,%s,%s,%s,%s,1000"
                         % (d.strftime("%Y-%m-%d"), c * 0.99, c * 1.01,
                            c * 0.98, c))
        with open(p, "ab") as f:
            f.write(("\n".join(extra) + "\n").encode())

    def edit_historical_close(self, sid, row, new_close):
        p = os.path.join(self.path, "research", "data_cache", "%s.csv" % sid)
        lines = open(p, encoding="utf-8").read().split("\n")
        parts = lines[row + 1].split(",")
        parts[4] = str(new_close)
        lines[row + 1] = ",".join(parts)
        _write(p, "\n".join(lines))

    def cleanup(self):
        shutil.rmtree(self.path, ignore_errors=True)


class TestPrefixIntegrity(unittest.TestCase):
    """Section 22 A-F. A legitimate append changes the whole-file hash, so the
    whole-file hash cannot be the test for historical integrity."""

    def setUp(self):
        self.r = Root({"1101": list(np.linspace(100, 120, 50)),
                       "2330": list(np.linspace(500, 600, 50))},
                      anchor_sessions=50)

    def tearDown(self):
        self.r.cleanup()

    def test_22a_exact_anchor_is_ANCHOR_MATCH(self):
        p = AC.prefix_integrity(self.r.path)
        self.assertEqual(p["prefix_integrity_status"], AC.ANCHOR_MATCH)
        self.assertEqual(p["reconstructed_prefix_identity"], p["anchor_identity"])
        self.assertEqual(p["raw_data_current_identity"], p["anchor_identity"])

    def test_22b_appended_sessions_are_ANCHOR_MATCH_AND_ADVANCED(self):
        self.r.append_sessions("1101", [121.0, 122.0])
        p = AC.prefix_integrity(self.r.path)
        self.assertEqual(p["prefix_integrity_status"],
                         AC.ANCHOR_MATCH_AND_ADVANCED)
        self.assertEqual(p["reconstructed_prefix_identity"], p["anchor_identity"])
        # the live identity MUST move -- that is the whole point
        self.assertNotEqual(p["raw_data_current_identity"], p["anchor_identity"])
        self.assertEqual(p["prefix_rows_dropped"], 2)

    def test_22c_edited_pre_anchor_close_is_HISTORICAL_PREFIX_DIVERGED(self):
        self.r.edit_historical_close("2330", 10, 999.0)
        self.r.append_sessions("2330", [601.0])
        p = AC.prefix_integrity(self.r.path)
        self.assertEqual(p["prefix_integrity_status"],
                         AC.HISTORICAL_PREFIX_DIVERGED)
        self.assertNotEqual(p["reconstructed_prefix_identity"],
                            p["anchor_identity"])

    def test_22c2_a_divergence_refuses_to_build(self):
        self.r.edit_historical_close("2330", 10, 999.0)
        with self.assertRaises(AC.AccountingDataError) as cm:
            AC.build(self.r.path)
        self.assertIn("HISTORICAL_PREFIX_DIVERGED", str(cm.exception))
        self.assertFalse(os.path.isdir(AC.current_dir(self.r.path)))

    def test_22d_post_anchor_edit_moves_the_current_identity_only(self):
        self.r.append_sessions("1101", [121.0, 122.0])
        a = AC.prefix_integrity(self.r.path)
        self.r.edit_historical_close("1101", 50, 500.0)      # a post-anchor row
        b = AC.prefix_integrity(self.r.path)
        self.assertEqual(b["prefix_integrity_status"],
                         AC.ANCHOR_MATCH_AND_ADVANCED)
        self.assertEqual(b["reconstructed_prefix_identity"], b["anchor_identity"])
        self.assertNotEqual(a["raw_data_current_identity"],
                            b["raw_data_current_identity"],
                            "a post-anchor restatement must be visible")

    def test_22e_wrong_digest_method_cannot_produce_a_match(self):
        """The V3 method applied to V2 data gives a clean, plausible, wrong
        answer. It must never be mistaken for agreement."""
        items = AC._read_cache_bytes(self.r.path)
        v2 = AC._cache_digest(items)
        v3_style = hashlib.sha256("".join(
            "%s:%s" % (s, hashlib.sha256(b).hexdigest())
            for s, b in sorted(items)).encode()).hexdigest()
        self.assertNotEqual(v2, v3_style)
        a = AC.anchor(self.r.path)
        self.assertEqual(v2, a["anchor_identity"])
        self.assertNotEqual(v3_style, a["anchor_identity"])

    def test_22f_the_two_digest_algorithms_are_not_interchangeable(self):
        """Also asserted against the real repository artifacts, not only the
        synthetic fixture."""
        from eod_integrity import cache_hash
        v3_dir = os.path.join(REPO, "research", "data_cache_v3")
        if not os.path.isdir(v3_dir):
            self.skipTest("no V3 cache in this worktree")
        syms = sorted(f[:-4] for f in os.listdir(v3_dir) if f.endswith(".csv"))
        v2_method = cache_hash(v3_dir, syms)
        per = {os.path.basename(q)[:-4]: AC.sha256_file(q)
               for q in sorted(glob.glob(os.path.join(v3_dir, "*.csv")))}
        v3_method = hashlib.sha256("".join(
            "%s:%s" % (k, v) for k, v in sorted(per.items())).encode()).hexdigest()
        self.assertNotEqual(v2_method, v3_method)
        with open(os.path.join(REPO, "reports", "data_integrity",
                               "DATA_BASELINE_V3_MANIFEST.json"),
                  encoding="utf-8") as f:
            frozen = json.load(f)["dataset_sha256"]
        self.assertEqual(v3_method, frozen)
        self.assertNotEqual(v2_method, frozen)

    def test_no_anchor_is_reported_not_assumed(self):
        os.unlink(os.path.join(self.r.path, AC.ANCHOR_NAME))
        p = AC.prefix_integrity(self.r.path)
        self.assertEqual(p["prefix_integrity_status"], AC.NO_ANCHOR)
        with self.assertRaises(AC.AccountingDataError):
            AC.build(self.r.path)

    def test_code_commit_is_not_coupled_to_the_data_anchor(self):
        """Section 5: a later git HEAD is a deployed fix, not data corruption."""
        p = AC.prefix_integrity(self.r.path)
        self.assertEqual(p["prefix_integrity_status"], AC.ANCHOR_MATCH)
        self.assertEqual(p["anchor_recorded_code_commit"], "deadbeef" * 5)
        man, _ = AC.build(self.r.path)
        self.assertNotEqual(man["code_commit"], man["anchor_recorded_code_commit"])
        self.assertEqual(man["prefix_integrity_status"], AC.ANCHOR_MATCH)


class TestAdjustmentAndInvariance(unittest.TestCase):

    def setUp(self):
        closes = list(np.linspace(100, 100, 40))        # flat, so events show
        # a dividend on session 20 drops the raw close by 5%
        for i in range(20, 40):
            closes[i] = 95.0
        # the raw step is at session index 20, so the ex-date is that session
        self.ex = SESSIONS[20].strftime("%Y-%m-%d")
        self.r = Root({"1101": closes},
                      events=[("1101", self.ex, "CASH_DIVIDEND", 0.95)],
                      anchor_sessions=40)

    def tearDown(self):
        self.r.cleanup()

    def test_the_event_removes_the_mechanical_step(self):
        man, _ = AC.build(self.r.path)
        _, frames = AC.load(self.r.path)
        f = frames["1101"]
        acc = f["accounting_close_continuity"]
        pre, post = acc.iloc[19], acc.iloc[20]
        self.assertAlmostEqual(post / pre, 1.0, places=12,
                               msg="the ex-dividend step survived adjustment")
        self.assertAlmostEqual(f["raw_close"].iloc[20] / f["raw_close"].iloc[19],
                               0.95, places=12)

    def test_11_raw_intraday_ratio_is_preserved(self):
        AC.build(self.r.path)
        _, frames = AC.load(self.r.path)
        f = frames["1101"]
        np.testing.assert_allclose(
            (f["raw_open"] / f["raw_close"]).to_numpy(),
            (f["accounting_open_continuity"]
             / f["accounting_close_continuity"]).to_numpy(),
            rtol=1e-12, atol=0)

    def test_12_future_event_invariance(self):
        """Adding an event strictly AFTER the mark must not change the
        entry-to-mark accounting return."""
        AC.build(self.r.path)
        side, cov = AC.load_sidecar(self.r.path), AC.load_coverage(self.r.path)
        _, frames = AC.load(self.r.path)
        e, m = SESSIONS[5], SESSIONS[25]
        before = AC.accounting_return("1101", e, m, frames, side, cov)

        # inject an event after the mark and rebuild from scratch
        self.r.write_registry([("1101", self.ex, "CASH_DIVIDEND", 0.95),
                               ("1101", SESSIONS[35].strftime("%Y-%m-%d"),
                                "CASH_DIVIDEND", 0.90)])
        AC.build(self.r.path)
        side2, cov2 = AC.load_sidecar(self.r.path), AC.load_coverage(self.r.path)
        _, frames2 = AC.load(self.r.path)
        after = AC.accounting_return("1101", e, m, frames2, side2, cov2)

        self.assertIsNotNone(before["continuity_return"])
        self.assertEqual(before["continuity_return"], after["continuity_return"])
        self.assertEqual(before["benchmark_open_raw"], after["benchmark_open_raw"])
        # and the dataset itself changed, so this is not a vacuous comparison
        self.assertNotEqual(
            frames["1101"]["ca_factor_cum"].iloc[-1],
            frames2["1101"]["ca_factor_cum"].iloc[-1])

    def test_10_both_price_families_are_persisted(self):
        AC.build(self.r.path)
        _, frames = AC.load(self.r.path)
        f = frames["1101"]
        for c in ("raw_open", "raw_close", "accounting_open_continuity",
                  "accounting_close_continuity"):
            self.assertIn(c, f.columns)
        # and they are genuinely different series after an event
        self.assertFalse(np.allclose(f["raw_close"].to_numpy(),
                                     f["accounting_close_continuity"].to_numpy()))

    def test_11_return_uses_compatible_semantics(self):
        """continuity_return must be accounting-open -> accounting-mark, never
        adjusted-close / raw-open."""
        AC.build(self.r.path)
        side, cov = AC.load_sidecar(self.r.path), AC.load_coverage(self.r.path)
        _, frames = AC.load(self.r.path)
        # entry AFTER the event, so ca_factor_cum(e) != 1 and the mixed
        # formula is genuinely a different number
        e, m = SESSIONS[25], SESSIONS[35]
        r = AC.accounting_return("1101", e, m, frames, side, cov)
        f = frames["1101"]
        self.assertNotEqual(float(f.at[e, "ca_factor_cum"]), 1.0,
                            "fixture does not exercise the distinction")
        want = (f.at[m, "accounting_close_continuity"]
                / f.at[e, "accounting_open_continuity"] - 1.0)
        self.assertEqual(r["continuity_return"], want)
        mixed = f.at[m, "accounting_close_continuity"] / f.at[e, "raw_open"] - 1.0
        self.assertNotAlmostEqual(r["continuity_return"], mixed, places=6)


class TestDeterminismAndPublication(unittest.TestCase):

    def setUp(self):
        self.r = Root({"1101": list(np.linspace(100, 110, 30)),
                       "2330": list(np.linspace(500, 520, 30))},
                      events=[("1101", "2024-01-15", "CASH_DIVIDEND", 0.97)],
                      anchor_sessions=30)

    def tearDown(self):
        self.r.cleanup()

    def test_14_two_clean_rebuilds_agree(self):
        a, _ = AC.build(self.r.path)
        b, _ = AC.build(self.r.path)
        self.assertEqual(a["output_sha256"], b["output_sha256"])
        # identical payload bytes too, not merely an identical digest
        fa = sorted(glob.glob(os.path.join(AC.previous_dir(self.r.path),
                                           "data", "*.csv")))
        fb = sorted(glob.glob(os.path.join(AC.current_dir(self.r.path),
                                           "data", "*.csv")))
        self.assertEqual(len(fa), len(fb))
        for x, y in zip(fa, fb):
            self.assertEqual(open(x, "rb").read(), open(y, "rb").read())

    def test_14b_wall_clock_is_not_in_the_hashed_payload(self):
        man, cur = AC.build(self.r.path)
        for p in glob.glob(os.path.join(cur, "data", "*.csv")):
            text = open(p, encoding="utf-8").read()
            self.assertNotIn(man["generated_at"], text)
            self.assertNotIn("generated_at", text)

    def test_16_previous_vintage_is_kept_for_rollback(self):
        a, _ = AC.build(self.r.path)
        self.r.append_sessions("1101", [111.0])
        b, _ = AC.build(self.r.path)
        self.assertNotEqual(a["output_sha256"], b["output_sha256"])
        prev = os.path.join(AC.previous_dir(self.r.path), AC.MANIFEST_NAME)
        self.assertTrue(os.path.isfile(prev))
        with open(prev, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["output_sha256"], a["output_sha256"])

    def test_16b_staging_is_not_visible_as_published(self):
        man, stage = AC.build(self.r.path, publish=False)
        self.assertFalse(os.path.isdir(AC.current_dir(self.r.path)))
        self.assertTrue(os.path.isfile(os.path.join(stage, AC.MANIFEST_NAME)))
        with self.assertRaises(AC.AccountingDataError):
            AC.load(self.r.path)

    def test_16c_a_failed_build_does_not_replace_the_good_vintage(self):
        good, _ = AC.build(self.r.path)
        self.r.edit_historical_close("1101", 5, 777.0)       # pre-anchor edit
        with self.assertRaises(AC.AccountingDataError):
            AC.build(self.r.path)
        man, _ = AC.load(self.r.path)
        self.assertEqual(man["output_sha256"], good["output_sha256"])

    def test_15_a_tampered_published_dataset_is_rejected(self):
        AC.build(self.r.path)
        p = os.path.join(AC.current_dir(self.r.path), "data", "1101.csv")
        with open(p, "a", encoding="utf-8") as f:
            f.write("2099-01-01,1,1,1,1,1,False\n")
        with self.assertRaises(AC.AccountingDataError):
            AC.load(self.r.path)

    def test_15b_registry_duplicate_fails_loud(self):
        self.r.write_registry([("1101", "2024-01-15", "CASH_DIVIDEND", 0.97),
                               ("1101", "2024-01-15", "CASH_DIVIDEND", 0.80)])
        with self.assertRaises(AC.AccountingDataError) as cm:
            AC.build(self.r.path)
        self.assertIn("duplicate", str(cm.exception))

    def test_15c_missing_registry_fails_loud(self):
        os.unlink(os.path.join(self.r.path, AC.SIDECAR_NAME))
        with self.assertRaises(AC.AccountingDataError):
            AC.build(self.r.path)

    def test_15d_missing_raw_open_fails_loud(self):
        p = os.path.join(self.r.path, "research", "data_cache", "1101.csv")
        lines = open(p, encoding="utf-8").read().split("\n")
        parts = lines[3].split(",")
        parts[1] = ""
        lines[3] = ",".join(parts)
        _write(p, "\n".join(lines))
        self.r.write_anchor(30)
        with self.assertRaises(AC.AccountingDataError) as cm:
            AC.build(self.r.path)
        self.assertIn("raw open", str(cm.exception))

    def test_15e_empty_cache_fails_loud(self):
        for p in glob.glob(os.path.join(self.r.path, "research", "data_cache",
                                        "*.csv")):
            os.unlink(p)
        with self.assertRaises(AC.AccountingDataError):
            AC.build(self.r.path)


class TestCoverage(unittest.TestCase):
    """Sections 7, 8 and 21."""

    def setUp(self):
        closes = list(np.linspace(100, 100, 40))
        split = list(np.linspace(100, 100, 40))
        for i in range(25, 40):
            split[i] = 25.0                       # an unregistered 4:1 split
        self.r = Root(
            {"1101": closes, "5903": closes, "0050": split},
            events=[("1101", "2024-01-26", "CASH_DIVIDEND", 0.95),
                    ("1101", "2024-02-02", "EX_RIGHT", 0.97),
                    ("1101", "2024-02-09", "CAPITAL_REDUCTION", 1.05)],
            coverage={"1101": "AUTHORITATIVE_TWSE_TWT49U",
                      "0050": "AUTHORITATIVE_TWSE_TWT49U",
                      "5903": "TPEX_AUTHORITATIVE_HISTORY_INCOMPLETE"},
            anchor_sessions=40)
        AC.build(self.r.path)
        self.side = AC.load_sidecar(self.r.path)
        self.cov = AC.load_coverage(self.r.path)
        _, self.frames = AC.load(self.r.path)

    def tearDown(self):
        self.r.cleanup()

    def _cov(self, sid, i, j):
        return AC.interval_coverage(sid, SESSIONS[i], SESSIONS[j],
                                    self.side, self.cov, self.frames)

    def test_8_event_free_authoritative_interval_is_complete(self):
        self.assertEqual(self._cov("1101", 0, 10)["coverage_status"],
                         AC.CONTINUITY_ACCOUNTING_COMPLETE)

    def test_8b_cash_only_interval_is_complete(self):
        c = self._cov("1101", 15, 20)
        self.assertEqual(c["coverage_status"], AC.CONTINUITY_ACCOUNTING_COMPLETE)
        self.assertEqual(c["event_classes_in_interval"], ["CASH_DIVIDEND"])

    def test_8c_rights_interval_is_rights_incomplete(self):
        c = self._cov("1101", 15, 25)
        self.assertEqual(c["coverage_status"], AC.CASH_COMPLETE_RIGHTS_INCOMPLETE)
        self.assertIn("EX_RIGHT", c["event_classes_in_interval"])

    def test_8d_structural_only_interval_is_structural(self):
        c = self._cov("1101", 27, 32)
        self.assertEqual(c["coverage_status"], AC.STRUCTURAL_EVENT_ACCOUNTED)
        self.assertEqual(c["event_classes_in_interval"], ["CAPITAL_REDUCTION"])

    def test_8e_statuses_are_not_collapsed_to_a_boolean(self):
        seen = {self._cov("1101", 0, 10)["coverage_status"],
                self._cov("1101", 15, 25)["coverage_status"],
                self._cov("1101", 27, 32)["coverage_status"],
                self._cov("5903", 0, 10)["coverage_status"],
                self._cov("0050", 20, 30)["coverage_status"]}
        self.assertGreaterEqual(len(seen), 4)

    # ---- section 21: the 5903 failure test ----------------------------
    def test_21_5903_can_never_be_called_continuity_complete(self):
        allowed = {AC.CA_COVERAGE_INCOMPLETE, AC.NO_EVENT_REGISTRY_INCOMPLETE}
        for i, j in ((0, 5), (0, 39), (10, 20), (30, 39)):
            c = self._cov("5903", i, j)
            self.assertIn(c["coverage_status"], allowed,
                          "5903 reached %s" % c["coverage_status"])
            for banned in (AC.CONTINUITY_ACCOUNTING_COMPLETE,
                           AC.CASH_COMPLETE_RIGHTS_INCOMPLETE,
                           AC.STRUCTURAL_EVENT_ACCOUNTED):
                self.assertNotEqual(c["coverage_status"], banned)
            self.assertEqual(c["ca_registry_coverage"],
                             "TPEX_AUTHORITATIVE_HISTORY_INCOMPLETE")

    def test_21b_5903_gets_no_manufactured_adjusted_return(self):
        r = AC.accounting_return("5903", SESSIONS[0], SESSIONS[30],
                                 self.frames, self.side, self.cov)
        self.assertEqual(r["return_status"],
                         AC.ACCOUNTING_CA_COVERAGE_INCOMPLETE)
        self.assertIsNone(r["continuity_return"])
        # raw market prices may still be shown
        self.assertIsNotNone(r["benchmark_open_raw"])
        self.assertIsNotNone(r["raw_benchmark_return"])

    def test_21c_missing_coverage_cannot_become_an_implicit_zero_adjustment(self):
        """If someone later declares 5903 authoritative while no TPEx registry
        exists, its event-free intervals would silently become COMPLETE. This
        test pins the declaration itself, so that change fails here."""
        p = os.path.join(REPO, AC.COVERAGE_NAME)
        if not os.path.isfile(p):
            self.skipTest("no repository coverage declaration")
        real = pd.read_csv(p, dtype={"symbol": str}).set_index("symbol")
        self.assertIn("5903", real.index)
        self.assertEqual(real.loc["5903", "ca_registry_coverage"],
                         "TPEX_AUTHORITATIVE_HISTORY_INCOMPLETE")
        self.assertEqual(real.loc["5903", "market"], "TPEX")
        self.assertEqual(int(real.loc["5903", "registry_event_count"]), 0)

    # ---- the unregistered-split guard --------------------------------
    def test_unexplained_discontinuity_blocks_an_adjusted_return(self):
        """0050's synthetic 4:1 split has no registry event. Registry silence
        must not be read as a zero adjustment."""
        c = self._cov("0050", 20, 30)
        self.assertEqual(c["coverage_status"], AC.CA_COVERAGE_INCOMPLETE)
        self.assertTrue(c["unexplained_discontinuity_in_interval"])
        r = AC.accounting_return("0050", SESSIONS[20], SESSIONS[30],
                                 self.frames, self.side, self.cov)
        self.assertEqual(r["return_status"],
                         AC.ACCOUNTING_CA_COVERAGE_INCOMPLETE)
        self.assertIsNone(r["continuity_return"])

    def test_the_guard_does_not_fire_outside_the_discontinuity(self):
        c = self._cov("0050", 0, 20)
        self.assertFalse(c["unexplained_discontinuity_in_interval"])
        self.assertEqual(c["coverage_status"], AC.CONTINUITY_ACCOUNTING_COMPLETE)

    def test_9_no_total_return_claim_anywhere(self):
        man, _ = AC.load(self.r.path)
        self.assertEqual(man["total_shareholder_return_status"],
                         "ECONOMIC_ACCOUNTING_INCOMPLETE")
        self.assertEqual(man["accounting_kind"], "CONTINUITY_PRICE_ACCOUNTING")
        self.assertFalse(man["is_a_model_input"])
        self.assertFalse(man["is_a_v3_promotion"])
        # A substring ban cannot tell a claim from its denial: the module
        # states 'this is not "true total return data"', which any such ban
        # would flag. Assert the structural facts and the disclaimer instead.
        self.assertIn("not_total_return_note", man)
        note = man["not_total_return_note"].lower()
        self.assertIn("continuity price accounting", note)
        self.assertIn("not", note)
        self.assertNotIn("total_return", man["accounting_kind"].lower())


class TestModelAccessGuard(unittest.TestCase):
    """Sections 1 and 20. The boundary is structural, not a convention."""

    MODEL_MODULES = (
        "dataset_transformer_eod.py", "train_transformer_eod.py",
        "inference_transformer_eod.py",
        os.path.join("research", "transformer_hybrid.py"),
        os.path.join("research", "transformer_portfolio.py"),
        os.path.join("research", "blended_decision_book.py"),
        os.path.join("research", "data.py"),
        os.path.join("research", "eod_integrity.py"),
    )
    BANNED = ("accounting_continuity", "accounting_continuity_v1",
              "ACCOUNTING_CONTINUITY", "corporate_actions_accounting_v1",
              "accounting_market_coverage_v1", "accounting_sidecar_build")

    def _roots(self):
        """Roots to scan, resolved from this file's location.

        The workspace was consolidated on 2026-10-02, so there is exactly one
        root and it is the production one. A second hardcoded `-prod` path used
        to be appended when it existed; that path is gone, and hardcoding it
        again would only re-create a reference that quietly stops matching.
        """
        return [REPO]

    def test_20_model_and_inference_modules_do_not_reference_accounting_data(self):
        checked = 0
        for root in self._roots():
            for rel in self.MODEL_MODULES:
                p = os.path.join(root, rel)
                if not os.path.isfile(p):
                    continue
                src = open(p, encoding="utf-8", errors="ignore").read()
                for b in self.BANNED:
                    self.assertNotIn(b, src, "%s references %s" % (p, b))
                checked += 1
        self.assertGreater(checked, 4, "the guard scanned almost nothing")

    def test_20b_the_whole_model_import_closure_is_clean(self):
        """Walk every module the production inference entry point imports and
        require none of them to reach the accounting data."""
        import ast as _ast
        for root in self._roots():
            entry = os.path.join(root, "inference_transformer_eod.py")
            if not os.path.isfile(entry):
                continue
            seen, queue = set(), ["inference_transformer_eod"]
            while queue:
                name = queue.pop()
                if name in seen:
                    continue
                seen.add(name)
                for cand in (os.path.join(root, name + ".py"),
                             os.path.join(root, "research", name + ".py")):
                    if not os.path.isfile(cand):
                        continue
                    src = open(cand, encoding="utf-8", errors="ignore").read()
                    for b in self.BANNED:
                        self.assertNotIn(b, src, "%s reaches %s" % (cand, b))
                    try:
                        tree = _ast.parse(src)
                    except SyntaxError:
                        break
                    for node in _ast.walk(tree):
                        if isinstance(node, _ast.Import):
                            queue += [a.name.split(".")[0] for a in node.names]
                        elif isinstance(node, _ast.ImportFrom) and node.module:
                            queue.append(node.module.split(".")[0])
                    break
            self.assertIn("transformer_portfolio", seen,
                          "the import walk did not reach the model code")

    def test_20c_the_accounting_builder_never_writes_model_data(self):
        src = open(os.path.join(REPO, "research", "accounting_continuity.py"),
                   encoding="utf-8").read()
        self.assertNotIn("data_cache_v3", src)
        self.assertNotIn("AI-Quant-research", src)
        # it reads the raw cache but must never write into it
        for line in src.splitlines():
            if "to_csv" in line or ("open(" in line and '"w' in line) or \
                    ("open(" in line and '"a' in line):
                self.assertNotIn("data_cache", line, line.strip())

    def test_2_output_lives_outside_model_feature_directories(self):
        self.assertIn(os.path.join("reports", "operations"), AC.OUT_DIRNAME)
        self.assertNotIn("data_cache", AC.OUT_DIRNAME)


class TestAgainstV3(unittest.TestCase):
    """Cross-check: the forward-adjusted representation must give the SAME
    interval ratios as the frozen back-adjusted V3 series it replaces."""

    def test_interval_ratios_match_the_v3_continuity_series(self):
        v3 = os.path.join(REPO, "research", "data_cache_v3", "2330.csv")
        raw = os.path.join(REPO, "research", "data_cache", "2330.csv")
        if not (os.path.isfile(v3) and os.path.isfile(raw)):
            self.skipTest("V3 or raw cache absent")
        side = AC.load_sidecar(REPO)
        ev = side[side["symbol"] == "2330"]
        fr = AC._symbol_frame("2330", raw, ev)
        fr["date"] = pd.to_datetime(fr["date"])
        fr = fr.set_index("date")

        d3 = AC.read_exact(v3)
        d3["date"] = pd.to_datetime(d3["date"])
        d3 = (d3.sort_values("date").drop_duplicates("date", keep="last")
                .set_index("date"))
        common = fr.index.intersection(d3.index)
        self.assertGreater(len(common), 2000)

        mine = fr.loc[common, "accounting_close_continuity"].to_numpy(float)
        theirs = d3.loc[common, "price_continuity_close"].to_numpy(float)
        # both are the same series up to one global scale factor
        scale = theirs / mine
        np.testing.assert_allclose(scale, scale[0], rtol=1e-9, atol=0)
        # therefore every interval ratio agrees
        r_mine = mine[1:] / mine[:-1]
        r_theirs = theirs[1:] / theirs[:-1]
        np.testing.assert_allclose(r_mine, r_theirs, rtol=1e-9, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
