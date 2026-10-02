"""Daily acceptance check for the shadow dual accounting (5-session trial).

Exactly the seven things the brief asks to be verified each day, and nothing
else. No tuning, no thresholds derived from returns, no model inspection.

  1 NEXT_SESSION_OPEN        the benchmark open is the next trading session's
                             official raw open, for every row
  2 ACCOUNTING_DATA_FRESH    the published dataset reaches the latest signal
                             date and its history still matches the anchor
  3 COVERAGE_NOT_SILENT      every blocked interval has BOTH a null continuity
                             return AND a warning; every non-null continuity
                             return comes from a non-blocked interval
  4 SELECTION_UNCHANGED      stocks, actions and weights equal the saved books
  5 COST_CHARGED_ONCE        turnover x 0.006, once per (run, strategy), and no
                             cost anywhere on a position row
  6 LEGACY_PRESERVED         running the accounting does not touch
                             PAPER_LEDGER.csv or PAPER_REPORT.md
  7 HOLDINGS_UNCHANGED       my_holdings.csv is byte-identical BEFORE and
                             AFTER the accounting run

Checks 6 and 7 are why this script REGENERATES the accounting artifacts itself:
hashing the files, running the accounting, and hashing them again is the only
way to show the run left them alone. Everything else it does is read-only.

ON CHECK 7, AND WHY IT IS NOT A COMPARISON AGAINST A FROZEN BASELINE. An earlier
version required `my_holdings.csv` to equal the `canonical_holdings_sha256`
recorded in `PRODUCTION_BASELINE_V2.json`. That is the wrong invariant for
normal operation: the user trades manually, so real holdings are *supposed* to
change, and that rule would turn every genuine trade into an acceptance
failure — or, worse, invite rewriting a frozen historical baseline on every
trade until it recorded nothing.

The property actually worth protecting is narrower and permanent:

    ACCOUNTING AND REPORTING MUST NEVER MUTATE USER HOLDINGS.

So the check captures the holdings hash before the run, runs the accounting, and
requires the hash afterwards to be byte-identical. Whether holdings match the
historical baseline is recorded as INFORMATION (`holdings_matches_historical_baseline`),
never as a pass/fail condition. `PRODUCTION_BASELINE_V2.json` stays a frozen
historical record and is never rewritten by this tool.

Each run appends one row to `reports/operations/ACCOUNTING_ACCEPTANCE_LOG.csv`.
The log is append-only: a later run never edits or removes an earlier row, so
the five-session record cannot be quietly reshaped.

Usage:
  python research/accounting_acceptance_check.py            # check + log
  python research/accounting_acceptance_check.py --no-log   # check only
Exit code 0 = nothing failed, 1 = at least one check failed.
"""
import argparse
import datetime as _dt
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))

import accounting_continuity as AC          # noqa: E402
import paper_accounting as PA               # noqa: E402

LOG = os.path.join(ROOT, "reports", "operations",
                   "ACCOUNTING_ACCEPTANCE_LOG.csv")
LEGACY_FILES = ("PAPER_LEDGER.csv", "PAPER_REPORT.md")


def _sha(p):
    if not os.path.isfile(p):
        return "ABSENT"
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Check:
    """Three outcomes, not two.

    PENDING exists because the first version of this script reported PASS for
    NEXT_SESSION_OPEN after checking ZERO rows: the newest book's next session
    had not traded yet, so there was no benchmark open to compare and "no
    contradictions found" read as success. A check that verified nothing must
    never count towards the five-session acceptance.
    """

    def __init__(self):
        self.results = []

    def add(self, name, ok, detail, pending=False):
        self.results.append({"check": name, "ok": bool(ok) and not pending,
                             "pending": bool(pending), "detail": detail})
        return ok

    @property
    def failed(self):
        return [r for r in self.results if not r["ok"] and not r["pending"]]

    @property
    def pending(self):
        return [r for r in self.results if r["pending"]]

    @property
    def passed(self):
        """Counts towards the acceptance trial only if every check actually
        verified something and none failed."""
        return not self.failed and not self.pending

    @property
    def verdict(self):
        if self.failed:
            return "FAIL"
        return "PENDING" if self.pending else "PASS"


def run(root=ROOT):
    c = Check()

    # ---- hash the protected artifacts BEFORE the accounting runs ----------
    # checks 6 and 7: the only way to prove the run did not touch them
    pt = os.path.join(root, "reports", "paper_trading")
    before = {n: _sha(os.path.join(pt, n)) for n in LEGACY_FILES}
    holdings_path = os.path.join(root, "my_holdings.csv")
    holdings_before = _sha(holdings_path)

    manifest, frames = AC.load(root)
    pp, fp, sp, rp, mp, P, F, S = PA.write(root=root)

    after = {n: _sha(os.path.join(pt, n)) for n in LEGACY_FILES}
    moved = [n for n in LEGACY_FILES if before[n] != after[n]]
    c.add("LEGACY_PRESERVED", not moved,
          "unchanged: %s" % ", ".join("%s=%s" % (n, before[n][:12])
                                      for n in LEGACY_FILES)
          if not moved else "MODIFIED: %s" % moved)

    if not len(P):
        c.add("LEDGER_NON_EMPTY", False, "no position rows")
        return (c, manifest, P, F, S,
                _holdings_facts(root, holdings_before))
    latest = max(P["signal_asof"])

    # ---- 1 next-session open ------------------------------------------
    # Check the newest signal date whose next session has ACTUALLY TRADED.
    # The very newest book is generated on the night of its signal date, so its
    # next session has no open yet; checking that one verifies nothing.
    cal = PA.session_calendar(root)
    resolved = P[P["benchmark_open_timestamp"].notna()]
    newest_pending = latest not in set(resolved["signal_asof"])
    if not len(resolved):
        c.add("NEXT_SESSION_OPEN", False,
              "no row in the ledger has a resolved benchmark open yet, so "
              "nothing could be verified (signal %s, dataset %s)"
              % (latest, manifest["latest_date"]), pending=True)
    else:
        checked_asof = max(resolved["signal_asof"])
        g = resolved[resolved["signal_asof"] == checked_asof]
        pos = cal.searchsorted(pd.Timestamp(checked_asof))
        want = str(cal[pos + 1])[:10] if pos + 1 < len(cal) else None
        bad_date = sorted(set(g["benchmark_open_timestamp"]) - {want})
        bad_px, n_px = [], 0
        for _, r in g.iterrows():
            if not np.isfinite(r["benchmark_open_raw"]):
                bad_px.append((r["stock"], "benchmark open is null"))
                continue
            f = frames.get(r["stock"])
            d = pd.Timestamp(r["benchmark_open_timestamp"])
            if f is None or d not in f.index:
                bad_px.append((r["stock"], "no accounting row for %s" % d.date()))
            elif float(f.at[d, "raw_open"]) != float(r["benchmark_open_raw"]):
                bad_px.append((r["stock"], "open mismatch"))
            else:
                n_px += 1
        ok = (want is not None and not bad_date and not bad_px and n_px > 0)
        c.add("NEXT_SESSION_OPEN", ok,
              "signal %s -> benchmark open %s; %d rows compared against the "
              "published raw open, all equal%s"
              % (checked_asof, want, n_px,
                 "; newest book %s still awaiting its next session"
                 % latest if newest_pending else "")
              if ok else "rows compared %d, wrong dates %s, mismatches %s"
              % (n_px, bad_date, bad_px[:5]))

    # ---- 2 freshness and history --------------------------------------
    fresh = manifest["latest_date"] >= latest
    anchored = manifest["prefix_integrity_status"] in AC.PREFIX_OK
    c.add("ACCOUNTING_DATA_FRESH", fresh and anchored,
          "dataset %s reaches signal %s; prefix %s; sha %s"
          % (manifest["latest_date"], latest, manifest["prefix_integrity_status"],
             manifest["output_sha256"][:12]))

    # ---- 3 no silently-accepted coverage gap --------------------------
    problems = []
    for h in PA.HORIZONS:
        bl = P["coverage_blocked_%dd" % h].to_numpy(bool)
        ret = P["ret_%dd_next_open" % h].to_numpy(float)
        # a blocked interval must yield no continuity return
        if np.isfinite(ret[bl]).any():
            problems.append("h=%d: %d blocked rows still produced a continuity "
                            "return" % (h, int(np.isfinite(ret[bl]).sum())))
        # ...and must carry a warning
        if bl.any():
            w = P.loc[bl, "accounting_warning"].fillna("")
            if (w == "").any():
                problems.append("h=%d: %d blocked rows carry no warning"
                                % (h, int((w == "").sum())))
    # and the portfolio aggregates must be withheld wherever a held name blocked
    for h in PA.HORIZONS:
        blf = F["coverage_blocked_%dd" % h].to_numpy(bool)
        gr = F["gross_ret_%dd_next_open" % h].to_numpy(float)
        if np.isfinite(gr[blf]).any():
            problems.append("h=%d: a portfolio continuity aggregate survived a "
                            "blocked held name" % h)
    nblocked = int(P["coverage_blocked_20d"].sum())
    names = sorted({s for s in ",".join(F["coverage_blocked_symbols"]).split(",")
                    if s})
    c.add("COVERAGE_NOT_SILENT", not problems,
          "%d blocked position-rows at 20d, blocked held names %s; every one "
          "null and warned" % (nblocked, names or "none")
          if not problems else "; ".join(problems))

    # ---- 4 selection unchanged ----------------------------------------
    diffs = []
    for f in PA.book_files():
        n = os.path.basename(f)[:-4]
        b = pd.read_csv(f, dtype={"stock": str})
        gg = P[(P.signal_asof == n[:10]) & (P.strategy == n[11:])]
        if sorted(gg["stock"]) != sorted(b["stock"]):
            diffs.append("%s: membership" % n)
            continue
        a = gg.sort_values("stock")["target_weight"].to_numpy(float)
        bb = b.sort_values("stock")["weight"].to_numpy(float)
        if not np.array_equal(a, bb):
            diffs.append("%s: weights" % n)
    c.add("SELECTION_UNCHANGED", not diffs,
          "%d books: stocks and weights identical to the saved books"
          % len(PA.book_files()) if not diffs else "; ".join(diffs[:5]))

    # ---- 5 cost charged once ------------------------------------------
    cost_cols = [x for x in P.columns
                 if "cost" in x.lower() or "net_ret" in x.lower()]
    priced = F[F["estimated_cost"] != "UNAVAILABLE"].copy()
    bad_cost = []
    if len(priced):
        priced["estimated_cost"] = priced["estimated_cost"].astype(float)
        want_cost = (priced["turnover_contribution"].astype(float) * PA.COST_RATE)
        if not np.allclose(priced["estimated_cost"], want_cost,
                           rtol=1e-12, atol=0):
            bad_cost.append("estimated_cost != turnover * %g" % PA.COST_RATE)
    if cost_cols:
        bad_cost.append("position rows carry cost columns: %s" % cost_cols)
    if len(F) != F["run_id"].nunique():
        bad_cost.append("more than one cost row per run")
    c.add("COST_CHARGED_ONCE", not bad_cost,
          "%d priced rebalances at turnover x %g, %d GROSS_ONLY, 0 cost columns "
          "on %d position rows"
          % (len(priced), PA.COST_RATE,
             int((F["cost_basis"] == "GROSS_ONLY").sum()), len(P))
          if not bad_cost else "; ".join(bad_cost))

    # ---- 7 the accounting run did not mutate holdings -------------------
    holdings_after = _sha(holdings_path)
    if holdings_before == "ABSENT":
        c.add("HOLDINGS_UNCHANGED", False,
              "no my_holdings.csv in this worktree, so the invariant could not "
              "be evaluated", pending=True)
    else:
        same = holdings_after == holdings_before
        c.add("HOLDINGS_UNCHANGED", same,
              "my_holdings.csv byte-identical before and after the accounting "
              "run (%s)" % holdings_before[:12] if same else
              "THE ACCOUNTING RUN MUTATED HOLDINGS: %s -> %s"
              % (holdings_before[:12], holdings_after[:12]))

    return c, manifest, P, F, S, _holdings_facts(root, holdings_before)


def _holdings_facts(root, holdings_sha):
    """What holdings were in force, and whether they match the frozen
    historical baseline. The baseline comparison is INFORMATION: holdings are
    expected to drift from it as the user trades, and this tool never rewrites
    it."""
    bp = os.path.join(root, "reports", "operations", "PRODUCTION_BASELINE_V2.json")
    matches = "NO_BASELINE"
    if os.path.isfile(bp):
        try:
            with open(bp, encoding="utf-8") as f:
                want = json.load(f)["runtime_state_hashes"]["canonical_holdings_sha256"]
            matches = "YES" if want == holdings_sha else "NO_EXPECTED_AFTER_TRADES"
        except Exception:                       # noqa: BLE001
            matches = "BASELINE_UNREADABLE"
    return {"holdings_sha256": holdings_sha,
            "holdings_matches_historical_baseline": matches}


def append_log(c, manifest, P, F, extra=None):
    extra = extra or {}
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    row = {
        "checked_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "latest_signal_asof": max(P["signal_asof"]) if len(P) else "",
        "accounting_data_asof": manifest["latest_date"],
        "accounting_data_sha256": manifest["output_sha256"],
        "prefix_integrity_status": manifest["prefix_integrity_status"],
        "n_position_rows": len(P),
        "n_rebalances": len(F),
        "blocked_held_names": ",".join(sorted(
            {s for s in ",".join(F["coverage_blocked_symbols"]).split(",") if s})),
        "default_displayed_convention": PA.DEFAULT_DISPLAYED_CONVENTION,
        "holdings_sha256": extra.get("holdings_sha256", ""),
        # INFORMATION ONLY -- never a pass/fail condition. Holdings are expected
        # to drift from the frozen historical baseline as the user trades.
        "holdings_matches_historical_baseline":
            extra.get("holdings_matches_historical_baseline", ""),
        "verdict": c.verdict,
        "counts_towards_acceptance": c.passed,
    }
    for r in c.results:
        row[r["check"]] = ("PASS" if r["ok"]
                           else ("PENDING" if r["pending"] else "FAIL"))
    df = pd.DataFrame([row])
    # append-only: never rewrite earlier rows
    if os.path.isfile(LOG):
        df.to_csv(LOG, mode="a", header=False, index=False)
    else:
        df.to_csv(LOG, index=False)
    return LOG


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    c, manifest, P, F, S, hf = run()
    print("=== SHADOW DUAL ACCOUNTING — DAILY ACCEPTANCE CHECK ===")
    for r in c.results:
        tag = "PASS" if r["ok"] else ("PEND" if r["pending"] else "FAIL")
        print("  [%s] %-24s %s" % (tag, r["check"], r["detail"]))
    print()
    print("  default displayed convention: %s (unchanged)"
          % PA.DEFAULT_DISPLAYED_CONVENTION)
    print("  holdings in force: %s  (matches frozen historical baseline: %s "
          "-- information only, not a pass condition)"
          % (hf["holdings_sha256"][:12],
             hf["holdings_matches_historical_baseline"]))
    if not args.no_log:
        print("  appended to %s"
              % os.path.relpath(append_log(c, manifest, P, F, hf), ROOT))
    print()
    print("VERDICT: %s" % c.verdict)
    if c.pending:
        print("  PENDING means a check could not verify anything yet, usually "
              "because the newest book's next session has not traded. It does "
              "NOT count as one of the five acceptance sessions.")
    sys.exit(0 if not c.failed else 1)
