"""PAPER_ACCOUNTING_V1_NEXT_OPEN — paper accounting, labels and execution metadata.

APPROVED SCOPE ONLY. This module touches paper accounting, report labels and
execution metadata. It does NOT touch model weights, features, scores, target,
rankings, portfolio selection, target weights, holdings, scheduler timing or
broker connectivity. It reads existing saved books and the published accounting
dataset; it never writes a book.

PRICES COME FROM ACCOUNTING_CONTINUITY_DATA_V1, published at
`reports/operations/accounting_continuity_v1/current/`. This module does NOT
read `research/data_cache_v3`, and there is NO fallback to it: a missing or
stale accounting dataset is a loud failure, never a quiet downgrade to raw
returns under a NEXT_OPEN label.

ONE ENGINE. The return families below are different readings of one
computation, not separate implementations:

  ret_*_close_lag1        entry close(t+1), RAW prices        -- reproduces legacy
  ret_*_close_lag1_cont   entry close(t+1), continuity prices -- the bridge
  ret_*_next_open         entry open(t+1),  continuity prices -- THE new benchmark
  ret_*_next_open_raw     entry open(t+1),  RAW prices        -- execution reading

The convention effect is `next_open - close_lag1_cont`, with the
corporate-action treatment held fixed. A bare next-open-vs-legacy difference
would confound the execution convention with the corporate-action treatment.

RAW AND ACCOUNTING PRICES ARE NEVER MIXED:

  benchmark_open_raw          the official raw market open. THE user-facing
                              execution benchmark, comparable to a real fill.
  accounting_open_continuity  exists only for accounting math. Never displayed
                              as an executable price.

`ret_*_next_open` therefore runs accounting-open -> accounting-mark; it is never
adjusted-close / raw-open. `ret_*_next_open_raw` sits beside it as the pure
execution reading, which is corporate-action contaminated and labelled so.

FOUR SAFETY RULES, and nothing more elaborate:

  1. continuity accounting available        -> compute the continuity return
  2. coverage incomplete (e.g. 5903)        -> continuity return NULL + warning
  3. unexplained CA discontinuity inside
     the interval (e.g. 0050 / 2025-06-18)  -> continuity return NULL + warning
  4. accounting dataset stale for the date  -> fail loudly

Rules 2 and 3 apply PER HORIZON, because a 1-session interval can be clean while
the 20-session interval crosses the same event. They also propagate to the
portfolio row: if any HELD name is coverage-blocked, the portfolio continuity
return is NULL too. Averaging over the names that happen to be clean would
silently change the universe the average is taken over -- exactly the quiet
fallback these rules exist to prevent.

COST: the 60 bps research assumption is a PORTFOLIO-level charge on turnover,
`cost = turnover * 0.006`, charged once per (run, strategy). It is NEVER
deducted per stock. Where turnover is unavailable (the first book of a strategy
has no prior) the row is GROSS_ONLY and `estimated_cost` is UNAVAILABLE.

ACTUAL FILLS: none exist. `intraday_advisor` is explicitly observation-only
("No orders, no broker APIs ... order execution is not guaranteed"), so
`actual_fill_price` is always null and `benchmark_open_raw` is never
substituted for one.

LEGACY IS PRESERVED. `PAPER_LEDGER.csv` and `PAPER_REPORT.md` are never opened
for writing here; new accounting is versioned separately. The legacy numbers
stay exactly as originally reported, under the label
`LEGACY_CLOSE_LAG1 @ SUPERSEDED_CACHE_VINTAGE`: their stored values differ from
a fresh recomputation of their own definition by up to 2.97e-02 because they
were written against an earlier cache vintage, while this module's
`ret_*_close_lag1` reproduces that definition on current data to ~1e-10.

Usage:
  python research/paper_accounting.py        # ledgers + shadow dual report
"""
import datetime as _dt
import glob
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

PT_DIR = os.path.join(ROOT, "reports", "paper_trading")
BOOK_DIR = os.path.join(PT_DIR, "books")

ACCOUNTING_VERSION = "PAPER_ACCOUNTING_V1_NEXT_OPEN"
LEGACY_VERSION = "PAPER_ACCOUNTING_LEGACY_CLOSE_LAG1"
EXECUTION_CONVENTION = "NEXT_OPEN_BENCHMARK"
LEGACY_CONVENTION = "LEGACY_CLOSE_LAG1"
DEFAULT_DISPLAYED_CONVENTION = LEGACY_CONVENTION    # NOT switched yet
SLIPPAGE_MODEL = "NONE"
COST_BPS = 60.0                     # lumped research assumption
COST_RATE = COST_BPS / 1e4          # 0.006 applied to PORTFOLIO turnover
HORIZONS = (1, 5, 10, 20)
MODEL_HORIZON_SESSIONS = 20         # model horizon, NOT an order instruction

COST_BASIS_LABEL = "NET_UNDER_RESEARCH_COST_ASSUMPTION"
COST_DISCLOSURE = ("lumped %g bps on portfolio turnover; does NOT separately model "
                   "commission, Taiwan securities transaction tax, bid/ask spread, "
                   "opening-auction slippage or market impact" % COST_BPS)

BASIS_ORIGINAL = "ORIGINAL_REPORTED"
BASIS_RESTATED = "RESTATED_CURRENT_CACHE"

# The stored legacy ledger. Its cache vintage is NOT recoverable -- no manifest,
# hash or as-of date was recorded when it was written -- so the baseline field
# says UNKNOWN_HISTORICAL_VINTAGE. The only provenance that may be asserted
# about it is what can be measured today: the hash of the file itself.
LEGACY_LABEL = "LEGACY_CLOSE_LAG1 @ SUPERSEDED_CACHE_VINTAGE"
LEGACY_BASELINE = "UNKNOWN_HISTORICAL_VINTAGE"

# the coverage outcomes that forbid a continuity return (rules 2 and 3)
COVERAGE_BLOCKED = (AC.CA_COVERAGE_INCOMPLETE, AC.NO_EVENT_REGISTRY_INCOMPLETE)

WARN_PREFIX = "ACCOUNTING_CA_COVERAGE_INCOMPLETE"
WARN_COVERAGE = (WARN_PREFIX + ": corporate-action history is not authoritative "
                 "for this symbol over this interval; no continuity return is "
                 "produced. Raw prices are still shown.")
WARN_DISCONTINUITY = (WARN_PREFIX + ": an unexplained price discontinuity falls "
                      "inside this interval and no registry event accounts for "
                      "it; no continuity return is produced. Raw prices are "
                      "still shown.")

PROV_COLS = ("accounting_data_version", "accounting_data_sha256",
             "accounting_data_asof", "accounting_kind", "price_data_baseline",
             "raw_price_cache_sha256", "raw_price_latest_date",
             "prefix_integrity_status", "anchor_identity", "anchor_asof",
             "corporate_action_registry_sha256", "market_coverage_sha256",
             "total_shareholder_return_status")


class SyntheticPriceError(RuntimeError):
    """Raised rather than inventing a missing open, mark or coverage claim."""


class StaleAccountingDataError(RuntimeError):
    """Rule 4. The published accounting dataset does not reach the date asked
    of it, so no accounting answer exists for that date yet."""


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generated_at():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


# ------------------------------------------------------------------- inputs
def book_files():
    return sorted(glob.glob(os.path.join(BOOK_DIR, "*.csv")))


def load_accounting(root=ROOT):
    """The published ACCOUNTING_CONTINUITY_DATA_V1 dataset.

    No fallback. If it is absent, or does not match its own manifest,
    `accounting_continuity.load` raises and this module stops.
    """
    return AC.load(root)


def assert_not_stale(manifest, needed_date):
    """Rule 4, fail loudly.

    `needed_date` is the latest SIGNAL date being accounted for. If the
    accounting dataset does not even reach it, the dataset is stale for this
    request and no number is produced.

    Not to be confused with an immature horizon: a 20-session mark lying beyond
    the dataset simply has not happened yet, which is normal and yields a null
    for that horizon with no warning.
    """
    latest = str(manifest.get("latest_date") or "")
    if not latest:
        raise StaleAccountingDataError(
            "ACCOUNTING_DATA_STALE: the accounting manifest carries no latest_date")
    if latest < str(needed_date)[:10]:
        raise StaleAccountingDataError(
            "ACCOUNTING_DATA_STALE: the published accounting dataset reaches %s "
            "but accounting was requested for signal date %s. Rebuild it with "
            "`python research/accounting_continuity.py build` after the raw EOD "
            "refresh; no accounting number is produced from stale data."
            % (latest, str(needed_date)[:10]))


def session_calendar(root=ROOT):
    """The SAME session calendar the legacy ledger uses, built from `root`.

    `paper_trading.evaluate` derives `all_dates` from
    `transformer_hybrid._cache_frames()`: the union of dates over every
    NON-ETF symbol in SECTOR_MAP -- about 110 names, not just the ~75 that
    appear in books. Building it from book symbols alone shifts `pos+1`
    whenever a session exists only in the wider universe, which silently moves
    the entry and mark dates; that mistake produced reconstruction errors up to
    2.97e-02 against the legacy ledger.

    Reconstructed here from the same files with the same `!= "etf"` filter,
    rather than by calling `_cache_frames()`, for two reasons: it honours
    `root` (so a test can supply its own cache instead of silently getting the
    real one), and it keeps the accounting layer from importing model code.
    `tests/test_paper_accounting.py` asserts the two agree date-for-date on the
    real cache, so this is a reconstruction and not a redefinition.
    """
    from data import SECTOR_MAP
    cache = os.path.join(root, "research", "data_cache")
    dates = set()
    for q in sorted(glob.glob(os.path.join(cache, "*.csv"))):
        sid = os.path.basename(q)[:-4]
        if SECTOR_MAP.get(sid) == "etf":
            continue
        dates |= set(pd.to_datetime(pd.read_csv(q, usecols=["date"])["date"]))
    return pd.DatetimeIndex(sorted(dates))


def _at(frames, sid, date, col):
    d = frames.get(sid)
    if d is None or date not in d.index:
        return np.nan
    v = d.at[date, col]
    return float(v) if pd.notna(v) else np.nan


def _ratio(num, den):
    return (num / den - 1.0) if (np.isfinite(num) and np.isfinite(den)
                                 and den > 0) else np.nan


# -------------------------------------------------------------- provenance
def price_data_provenance(manifest=None, root=ROOT):
    """Where the accounting prices came from, taken from the dataset's own
    manifest rather than recomputed here.

    Deliberately NOT a comparison against the frozen research
    `DATA_BASELINE_V2` manifest. The production raw cache advances every night
    by design, so that comparison would read DIVERGED on every row every night.
    The anchor/prefix model in `accounting_continuity` is the correct test, and
    its verdict is carried through unchanged.
    """
    if manifest is None:
        manifest, _ = load_accounting(root)
    return {
        "accounting_data_version": manifest["schema_version"],
        "accounting_data_sha256": manifest["output_sha256"],
        "accounting_data_asof": manifest["latest_date"],
        "accounting_kind": manifest["accounting_kind"],
        "price_data_baseline": "ACCOUNTING_CONTINUITY_DATA_V1",
        "raw_price_cache_sha256": manifest["raw_price_cache_sha256"],
        "raw_price_latest_date": manifest["raw_price_latest_date"],
        "prefix_integrity_status": manifest["prefix_integrity_status"],
        "anchor_identity": manifest["anchor_identity"],
        "anchor_asof": manifest["anchor_asof"],
        "corporate_action_registry_sha256":
            manifest["corporate_action_registry_identity"],
        "market_coverage_sha256": manifest["market_coverage_identity"],
        "total_shareholder_return_status":
            manifest["total_shareholder_return_status"],
    }


def legacy_provenance():
    """Everything that may honestly be said about the stored legacy ledger.

    The file is read, hashed and labelled. It is not modified, and no cache
    vintage, as-of date or baseline is attributed to it, because none was
    recorded when it was written.
    """
    p = os.path.join(PT_DIR, "PAPER_LEDGER.csv")
    rec = {
        "artifact": "reports/paper_trading/PAPER_LEDGER.csv",
        "accounting_version": LEGACY_VERSION,
        "vintage_label": LEGACY_LABEL,
        "calculation_basis": BASIS_ORIGINAL,
        "price_data_baseline": LEGACY_BASELINE,
        "price_data_sha256": "UNRECORDED",
        "price_data_asof": "UNRECORDED",
        "evidence_of_superseded_vintage": (
            "its stored values differ from a fresh recomputation of its own "
            "definition on the current cache by up to 2.97e-02; the same "
            "recomputation reproduces the definition to ~1e-10, so the "
            "difference is the cache vintage, not the formula"),
        "modified_by_this_module": False,
        # when the LABEL was attached -- deliberately not the ledger's
        # generated_at, because this describes a different artifact
        "labelled_at": generated_at(),
    }
    if os.path.exists(p):
        rec["observed_sha256"] = _sha256_file(p)
        rec["observed_bytes"] = os.path.getsize(p)
    else:
        rec["observed_sha256"] = "ABSENT"
    return rec


def _legacy_column(col):
    """A column of the legacy ledger, keyed by (asof, strategy), AS ORIGINALLY
    REPORTED. Never recomputed here."""
    p = os.path.join(PT_DIR, "PAPER_LEDGER.csv")
    if not os.path.exists(p):
        return {}
    d = pd.read_csv(p)
    if col not in d.columns:
        return {}
    return {(str(r["asof"])[:10], r["strategy"]): r[col] for _, r in d.iterrows()}


def legacy_turnover():
    """Portfolio turnover as the LEGACY ledger already records it."""
    return _legacy_column("turnover")


def legacy_gross(horizon):
    """The legacy ledger's own reported gross return for a horizon."""
    return _legacy_column("ret_%dd" % horizon)


# ------------------------------------------------------------------ ledgers
def positions_ledger(root=ROOT):
    """One row per (run_id, signal_asof, strategy, stock)."""
    files = book_files()
    if not files:
        return pd.DataFrame()
    books = {}
    for f in files:
        b = pd.read_csv(f, dtype={"stock": str})
        name = os.path.basename(f)[:-4]
        books[(name[:10], name[11:])] = b

    manifest, frames = load_accounting(root)
    assert_not_stale(manifest, max(a for a, _ in books))
    side, cov = AC.load_sidecar(root), AC.load_coverage(root)

    cal = session_calendar(root)
    prov = price_data_provenance(manifest)
    gen_at = generated_at()

    rows = []
    for (asof, strat), b in sorted(books.items()):
        prev = _prev_book(books, strat, asof)
        pos = cal.searchsorted(pd.Timestamp(asof))
        entry_date = cal[pos + 1] if pos + 1 < len(cal) else None
        for _, r in b.iterrows():
            sid = r["stock"]
            rec = {
                "run_id": "%s_%s" % (asof, strat),
                "signal_asof": asof,
                "strategy": strat,
                "stock": sid,
                "action": _action(prev, sid),
                "target_weight": float(r["weight"]),
                "prior_weight": _prior_weight(prev, sid),
                "intended_execution_date": (str(entry_date)[:10] if entry_date
                                            is not None else None),
                "execution_convention": EXECUTION_CONVENTION,
                "accounting_version": ACCOUNTING_VERSION,
                # recomputed from the published accounting dataset; NOT what the
                # old accounting reported at the time -- that is the legacy ledger
                "calculation_basis": BASIS_RESTATED,
                "model_horizon_sessions": MODEL_HORIZON_SESSIONS,
                "slippage_model": SLIPPAGE_MODEL,
                "generated_at": gen_at,
                # THE execution benchmark: a raw market price
                "benchmark_open_raw": np.nan,
                "benchmark_open_timestamp": None,
                # accounting math only -- never an executable price
                "accounting_open_continuity": np.nan,
                "entry_close_lag1_raw": np.nan,
                "entry_close_lag1_continuity": np.nan,
                "actual_fill_price": None,       # no source exists
                "actual_fill_timestamp": None,
                "fill_status": "BENCHMARK_ONLY_NO_ACTUAL_FILL",
                "accounting_warning": "",
            }
            rec.update(prov)

            if entry_date is not None:
                rec["benchmark_open_raw"] = _at(frames, sid, entry_date, "raw_open")
                rec["benchmark_open_timestamp"] = str(entry_date)[:10]
                rec["accounting_open_continuity"] = _at(
                    frames, sid, entry_date, "accounting_open_continuity")
                rec["entry_close_lag1_raw"] = _at(frames, sid, entry_date, "raw_close")
                rec["entry_close_lag1_continuity"] = _at(
                    frames, sid, entry_date, "accounting_close_continuity")

            warnings = []
            for h in HORIZONS:
                mark = (cal[pos + 1 + h] if entry_date is not None
                        and pos + 1 + h < len(cal) else None)
                m_raw = m_cont = np.nan
                blocked, status = False, None
                if mark is not None:
                    rec["mark_%dd_date" % h] = str(mark)[:10]
                    m_raw = _at(frames, sid, mark, "raw_close")
                    m_cont = _at(frames, sid, mark, "accounting_close_continuity")
                    c = AC.interval_coverage(sid, entry_date, mark, side, cov,
                                             frames)
                    status = c["coverage_status"]
                    blocked = status in COVERAGE_BLOCKED
                    if blocked:
                        warnings.append(
                            WARN_DISCONTINUITY
                            if c["unexplained_discontinuity_in_interval"]
                            else WARN_COVERAGE)
                rec["mark_%dd_raw" % h] = m_raw
                rec["mark_%dd_continuity" % h] = m_cont
                rec["coverage_%dd" % h] = status
                rec["coverage_blocked_%dd" % h] = blocked

                e_raw = rec["entry_close_lag1_raw"]
                e_cont = rec["entry_close_lag1_continuity"]
                bo_raw = rec["benchmark_open_raw"]
                bo_cont = rec["accounting_open_continuity"]

                # legacy reproduction: raw close(t+1) -> raw close(t+1+h)
                rec["ret_%dd_close_lag1" % h] = _ratio(m_raw, e_raw)
                # the bridge: continuity close -> continuity close
                rec["ret_%dd_close_lag1_cont" % h] = (
                    np.nan if blocked else _ratio(m_cont, e_cont))
                # THE new benchmark: accounting open -> accounting mark
                rec["ret_%dd_next_open" % h] = (
                    np.nan if blocked else _ratio(m_cont, bo_cont))
                # the pure execution reading: corporate-action contaminated,
                # shown even when coverage blocks the continuity number because
                # raw prices are facts
                rec["ret_%dd_next_open_raw" % h] = _ratio(m_raw, bo_raw)

            rec["accounting_warning"] = " | ".join(sorted(set(warnings)))
            rows.append(rec)

    P = pd.DataFrame(rows)
    _assert_chronology(P)
    _assert_benchmark_is_populated(P)
    return P


def _assert_benchmark_is_populated(P):
    """Refuse to publish a NEXT_OPEN ledger with no next-open prices in it.

    An empty benchmark is not a degraded benchmark, it is the absence of one.
    Individual missing opens stay missing; this fires only when the whole
    benchmark failed to resolve.
    """
    if not len(P):
        return
    want = P["intended_execution_date"].notna()
    if want.any() and not P.loc[want, "benchmark_open_raw"].notna().any():
        raise SyntheticPriceError(
            "no benchmark open could be resolved for any of %d rows: the "
            "published accounting dataset did not supply raw opens. The "
            "NEXT_OPEN benchmark cannot be computed." % int(want.sum()))


def _prev_book(books, strat, asof):
    cands = sorted(a for (a, s) in books if s == strat and a < asof)
    return books.get((cands[-1], strat)) if cands else None


def _action(prev, sid):
    if prev is None:
        return "INITIAL"
    return "HOLD" if sid in set(prev["stock"]) else "BUY"


def _prior_weight(prev, sid):
    if prev is None:
        return np.nan
    w = prev[prev["stock"] == sid]["weight"]
    return float(w.iloc[0]) if len(w) else 0.0


def _assert_chronology(P):
    """The benchmark open must come from a session AFTER the signal."""
    sub = P.dropna(subset=["intended_execution_date"])
    bad = sub[sub["intended_execution_date"] <= sub["signal_asof"]]
    if len(bad):
        raise SyntheticPriceError(
            "benchmark_open date is not strictly after signal_asof for %d rows"
            % len(bad))


def portfolio_ledger(P=None, root=ROOT):
    """One row per (run_id, signal_asof, strategy). Cost is charged HERE only."""
    P = positions_ledger(root) if P is None else P
    if not len(P):
        return pd.DataFrame()
    legacy = legacy_turnover()
    leg = legacy_provenance()
    gen_at = P["generated_at"].iloc[0]          # copied, never re-clocked
    rows = []
    for (run_id, asof, strat), g in P.groupby(["run_id", "signal_asof", "strategy"]):
        w = g["target_weight"].to_numpy(float)
        held = w > 0
        rec = {"run_id": run_id, "signal_asof": asof, "strategy": strat,
               "accounting_version": ACCOUNTING_VERSION,
               "execution_convention": EXECUTION_CONVENTION,
               "calculation_basis": BASIS_RESTATED,
               "intended_execution_date": g["intended_execution_date"].iloc[0],
               "slippage_model": SLIPPAGE_MODEL,
               "n_names": int(len(g)),
               "benchmark_open_coverage":
                   float(g["benchmark_open_raw"].notna().mean()),
               "generated_at": gen_at}
        for c in PROV_COLS:
            rec[c] = g[c].iloc[0]

        for fam in ("close_lag1", "close_lag1_cont", "next_open",
                    "next_open_raw"):
            for h in HORIZONS:
                r = g["ret_%dd_%s" % (h, fam)].to_numpy(float)
                ok = np.isfinite(r)
                rec["gross_ret_%dd_%s" % (h, fam)] = (
                    float(np.sum(w[ok] * r[ok]) / max(w[ok].sum(), 1e-9))
                    if ok.any() else np.nan)

        # Rules 2 and 3 at portfolio level. If any HELD name is
        # coverage-blocked, the continuity aggregates are withheld. Averaging
        # over the names that happen to be clean would silently change the
        # universe the average is taken over.
        blocked_syms = []
        for h in HORIZONS:
            bl = g["coverage_blocked_%dd" % h].to_numpy(bool) & held
            rec["coverage_blocked_%dd" % h] = bool(bl.any())
            if bl.any():
                blocked_syms += list(g["stock"].to_numpy()[bl])
                rec["gross_ret_%dd_close_lag1_cont" % h] = np.nan
                rec["gross_ret_%dd_next_open" % h] = np.nan
        rec["coverage_blocked_symbols"] = ",".join(sorted(set(blocked_syms)))
        rec["accounting_warning"] = (
            "%s: continuity aggregates withheld for the affected horizons; "
            "blocked held names: %s"
            % (WARN_PREFIX, rec["coverage_blocked_symbols"])
            if blocked_syms else "")

        # Turnover is READ from the legacy ledger, never recomputed, so it keeps
        # the legacy ledger's provenance: an ORIGINAL_REPORTED number of an
        # unrecoverable cache vintage sitting in an otherwise restated row.
        t = legacy.get((asof, strat), np.nan)
        rec["turnover_contribution"] = t
        rec["turnover_source"] = leg["vintage_label"]
        rec["turnover_source_calculation_basis"] = leg["calculation_basis"]
        rec["turnover_source_price_data_baseline"] = leg["price_data_baseline"]
        rec["turnover_source_sha256"] = leg["observed_sha256"]
        if np.isfinite(t):
            rec["estimated_cost"] = float(t * COST_RATE)
            rec["cost_basis"] = COST_BASIS_LABEL
            for h in HORIZONS:
                gr = rec["gross_ret_%dd_next_open" % h]
                rec["net_ret_%dd_next_open" % h] = (
                    gr - rec["estimated_cost"] if np.isfinite(gr) else np.nan)
        else:
            rec["estimated_cost"] = "UNAVAILABLE"
            rec["cost_basis"] = "GROSS_ONLY"
            for h in HORIZONS:
                rec["net_ret_%dd_next_open" % h] = np.nan
        rec["fill_status"] = "BENCHMARK_ONLY_NO_ACTUAL_FILL"
        rows.append(rec)
    return pd.DataFrame(rows)


# ------------------------------------------------------- shadow dual report
def shadow_dual(F):
    """Side-by-side LEGACY_CLOSE_LAG1 vs NEXT_OPEN_BENCHMARK, per rebalance.

    The legacy figures are the ones the legacy ledger ORIGINALLY REPORTED, read
    straight out of `PAPER_LEDGER.csv`. They are not recomputed, so this table
    never restates legacy history.
    """
    leg = {h: legacy_gross(h) for h in HORIZONS}
    rows = []
    for _, r in F.iterrows():
        k = (r["signal_asof"], r["strategy"])
        rec = {
            "signal_asof": r["signal_asof"],
            "strategy": r["strategy"],
            "intended_execution_date": r["intended_execution_date"],
            "default_displayed_convention": DEFAULT_DISPLAYED_CONVENTION,
            "legacy_convention": LEGACY_CONVENTION,
            "legacy_vintage_label": LEGACY_LABEL,
            "next_open_convention": EXECUTION_CONVENTION,
            "turnover": r["turnover_contribution"],
            "estimated_cost": r["estimated_cost"],
            "cost_basis": r["cost_basis"],
            "coverage_blocked_20d": r["coverage_blocked_20d"],
            "coverage_blocked_symbols": r["coverage_blocked_symbols"],
            "accounting_data_sha256": r["accounting_data_sha256"],
            "accounting_data_asof": r["accounting_data_asof"],
        }
        for h in HORIZONS:
            rec["legacy_gross_ret_%dd" % h] = leg[h].get(k, np.nan)
            rec["next_open_gross_ret_%dd" % h] = r["gross_ret_%dd_next_open" % h]
            rec["next_open_gross_ret_%dd_raw_prices" % h] = \
                r["gross_ret_%dd_next_open_raw" % h]
            rec["next_open_net_ret_%dd" % h] = r["net_ret_%dd_next_open" % h]
        rows.append(rec)
    return pd.DataFrame(rows)


def shadow_report_md(S, manifest):
    matured = S.dropna(subset=["next_open_gross_ret_20d"])
    lines = [
        "# Paper-trading SHADOW DUAL ACCOUNTING",
        "",
        "Both conventions are shown side by side. **The default displayed "
        "convention is still `%s`** — this report adds a second view, it does "
        "not replace the first, and nothing here changes the legacy ledger."
        % DEFAULT_DISPLAYED_CONVENTION,
        "",
        "| | |",
        "|---|---|",
        "| `LEGACY_CLOSE_LAG1` | entry at close(t+1), raw prices, **as "
        "originally reported** in `PAPER_LEDGER.csv` (`%s`) |" % LEGACY_LABEL,
        "| `NEXT_OPEN_BENCHMARK` | entry at open(t+1); continuity accounting "
        "prices for the return, raw open as the execution benchmark |",
        "| accounting dataset | `%s…` as of `%s` |"
        % (manifest["output_sha256"][:16], manifest["latest_date"]),
        "| cost | %s |" % COST_DISCLOSURE,
        "| total shareholder return | `%s` |"
        % manifest["total_shareholder_return_status"],
        "",
        "`%d` rebalances, `%d` with a matured 20-session continuity return."
        % (len(S), len(matured)),
        "",
    ]
    blocked = S[S["coverage_blocked_20d"].astype(bool)]
    if len(blocked):
        lines += [
            "## Withheld continuity returns (corporate-action coverage)", "",
            "These rebalances hold a name whose corporate-action history cannot "
            "support a continuity return over the 20-session interval. The "
            "continuity aggregate is **withheld rather than averaged over the "
            "remaining names**, which would silently change the universe. The "
            "raw-price execution reading is still available in the CSV.", "",
        ]
        for _, r in blocked.iterrows():
            lines.append("- `%s` / `%s` — blocked held names: `%s`"
                         % (r["signal_asof"], r["strategy"],
                            r["coverage_blocked_symbols"] or "n/a"))
        lines.append("")
    cols = ["signal_asof", "strategy", "legacy_gross_ret_20d",
            "next_open_gross_ret_20d", "turnover", "estimated_cost",
            "next_open_net_ret_20d", "cost_basis"]
    # Show the most recent MATURED rebalances. A plain tail() shows only the
    # newest books, whose 20-session marks have not happened yet, so every
    # number in the table reads NaN -- useless for a report meant to be read
    # daily. Immature rebalances are still in the CSV.
    body = matured if len(matured) else S
    lines += ["## Side by side — 20 sessions, gross unless stated", "",
              "Most recent **matured** rebalances (`%d` of `%d`; the rest have "
              "not reached their 20-session mark yet and are in the CSV)."
              % (len(matured), len(S)), "",
              "```", body[cols].tail(40).to_string(index=False), "```", "",
              "`next_open_gross_ret_*_raw_prices` in the CSV is the pure "
              "execution-benchmark reading. It is **corporate-action "
              "contaminated**; the continuity column is the accounting-correct "
              "one. The cost is charged **once at portfolio level** "
              "(`turnover × %g`), never per stock." % COST_RATE, ""]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- write
def write(out_dir=None, root=ROOT):
    """Write the V1 ledgers, the provenance manifest and the shadow dual report.

    `PAPER_LEDGER.csv` and `PAPER_REPORT.md` are never opened for writing, so
    the legacy numbers stay exactly as originally reported.
    """
    out_dir = out_dir or PT_DIR
    manifest, _ = load_accounting(root)
    P = positions_ledger(root)
    F = portfolio_ledger(P, root)
    S = shadow_dual(F)

    pp = os.path.join(out_dir, "PAPER_LEDGER_V1_POSITIONS.csv")
    fp = os.path.join(out_dir, "PAPER_LEDGER_V1_PORTFOLIO.csv")
    sp = os.path.join(out_dir, "PAPER_LEDGER_V1_SHADOW_DUAL.csv")
    mp = os.path.join(out_dir, "PAPER_LEDGER_V1_PROVENANCE.json")
    rp = os.path.join(out_dir, "PAPER_REPORT_SHADOW_DUAL.md")
    P.to_csv(pp, index=False, float_format=AC.FLOAT_FMT)
    F.to_csv(fp, index=False, float_format=AC.FLOAT_FMT)
    S.to_csv(sp, index=False, float_format=AC.FLOAT_FMT)
    with open(rp, "w", encoding="utf-8") as f:
        f.write(shadow_report_md(S, manifest))

    man = {
        "accounting_version": ACCOUNTING_VERSION,
        "execution_convention": EXECUTION_CONVENTION,
        "default_displayed_convention": DEFAULT_DISPLAYED_CONVENTION,
        "calculation_basis": BASIS_RESTATED,
        "slippage_model": SLIPPAGE_MODEL,
        "cost_bps": COST_BPS,
        "cost_scope": "PORTFOLIO_TURNOVER_ONLY",
        "cost_disclosure": COST_DISCLOSURE,
        "model_horizon_sessions": MODEL_HORIZON_SESSIONS,
        "model_horizon_is_an_order_instruction": False,
        "generated_at": (P["generated_at"].iloc[0] if len(P) else generated_at()),
        "price_source": "ACCOUNTING_CONTINUITY_DATA_V1",
        "reads_data_cache_v3": False,
        "fallback_to_raw_on_missing_accounting_data": False,
        "artifacts": {
            "positions": os.path.basename(pp),
            "portfolio": os.path.basename(fp),
            "shadow_dual": os.path.basename(sp),
            "shadow_report": os.path.basename(rp),
        },
        "legacy_ledger": legacy_provenance(),
    }
    man.update(price_data_provenance(manifest))
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    return pp, fp, sp, rp, mp, P, F, S


if __name__ == "__main__":
    pp, fp, sp, rp, mp, P, F, S = write()
    print("price source: ACCOUNTING_CONTINUITY_DATA_V1 "
          "(no data_cache_v3, no raw fallback)")
    print("wrote %s (%d position rows)" % (os.path.basename(pp), len(P)))
    print("wrote %s (%d portfolio rows)" % (os.path.basename(fp), len(F)))
    print("wrote %s (%d shadow rows)" % (os.path.basename(sp), len(S)))
    print("wrote %s" % os.path.basename(rp))
    print("wrote %s" % os.path.basename(mp))
    if len(F):
        nb = int(F["coverage_blocked_20d"].sum())
        print("20d continuity withheld for CA coverage on %d of %d rebalances"
              % (nb, len(F)))
        bad = sorted(set(",".join(F["coverage_blocked_symbols"]).split(",")) - {""})
        print("blocked held names: %s" % (bad or "none"))
    print("default displayed convention: %s (unchanged)"
          % DEFAULT_DISPLAYED_CONVENTION)
