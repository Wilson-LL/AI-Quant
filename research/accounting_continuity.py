"""ACCOUNTING_CONTINUITY_DATA_V1 — corporate-action-consistent price accounting
data for the PAPER ACCOUNTING layer only.

    LIVE RAW MARKET CACHE  +  CORPORATE-ACTION ACCOUNTING SIDECAR
                              |
                              v
                   ACCOUNTING_CONTINUITY_DATA_V1
                              |
                              v
                     PAPER ACCOUNTING ONLY

THIS IS NOT V3 PROMOTION. Not model, feature, target or inference promotion.
Nothing under training, inference, feature generation, score generation,
ranking, decision-book selection or portfolio construction may import this
module or read its output directory. A structural test enforces that.

It is also not total-return data. TOTAL_SHAREHOLDER_RETURN remains
ECONOMIC_ACCOUNTING_INCOMPLETE; what this provides is CONTINUITY PRICE
ACCOUNTING. Corporate-action price continuity is not complete shareholder
wealth accounting for every event class.

POINT-IN-TIME BY CONSTRUCTION. The published series is FORWARD-adjusted:

    ca_factor_cum(d)  = product of adjustment_factor over events with
                        event_date <= d
    accounting_*(d)   = raw_*(d) / ca_factor_cum(d)

so an entry-to-mark ratio is

    accounting_close(m) / accounting_open(e)
      = (raw_close(m) / raw_open(e)) * ca_factor_cum(e) / ca_factor_cum(m)
      = (raw_close(m) / raw_open(e)) / product of factors in (e, m]

which depends only on events in the interval. An event strictly after the mark
changes nothing -- no as-of pinning, no future-event schedule needed to restate
a matured interval. (The familiar BACK-adjusted form
`raw[t] * prod(factor over events > t)` gives the identical interval ratio, but
every stored value depends on the as-of date, so adding one future event
restates the whole series. That is the property being avoided here.)

RAW PRICE VS ACCOUNTING PRICE. Both are persisted and they are not
interchangeable:

  benchmark_open_raw            the official raw market open. This is the
                                NEXT_OPEN execution benchmark, the number an
                                operator can compare against a real fill.
  accounting_open_continuity    a mathematical accounting representation. It
                                is forward-adjusted and MUST NEVER be presented
                                as an executable market price.

Same distinction for mark_close_raw vs mark_close_continuity.

ABSENCE OF A REGISTRY EVENT IS NOT EVIDENCE OF NO EVENT. 0050's 2025-06-18 ETF
unit split (raw close 188.65 -> 47.57, ratio 0.2522) is absent from the
authoritative TWSE registry, yet 0050 is in the reporting scope. Treating registry
silence as a zero adjustment would have fabricated a -75% return. Two
independent guards therefore exist: an explicit per-symbol coverage declaration,
and a scan for raw discontinuities that no registry event reconciles.

Usage:
  python research/accounting_continuity.py build      # manual, deterministic
  python research/accounting_continuity.py status     # provenance only
"""
import datetime as _dt
import glob
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))

SCHEMA_VERSION = "ACCOUNTING_CONTINUITY_V1"

OUT_DIRNAME = os.path.join("reports", "operations", "accounting_continuity_v1")
MANIFEST_NAME = "ACCOUNTING_CONTINUITY_V1_MANIFEST.json"
RAW_CACHE_DIRNAME = os.path.join("research", "data_cache")
SIDECAR_NAME = os.path.join("reports", "data_integrity",
                            "corporate_actions_accounting_v1.csv")
COVERAGE_NAME = os.path.join("reports", "data_integrity",
                             "accounting_market_coverage_v1.csv")
ANCHOR_NAME = os.path.join("reports", "operations", "PRODUCTION_BASELINE_V2.json")

# ---------------------------------------------------------------- prefix states
ANCHOR_MATCH = "ANCHOR_MATCH"
ANCHOR_MATCH_AND_ADVANCED = "ANCHOR_MATCH_AND_ADVANCED"
HISTORICAL_PREFIX_DIVERGED = "HISTORICAL_PREFIX_DIVERGED"
NO_ANCHOR = "NO_ANCHOR"
PREFIX_OK = (ANCHOR_MATCH, ANCHOR_MATCH_AND_ADVANCED)

# ------------------------------------------------------------- coverage states
CONTINUITY_ACCOUNTING_COMPLETE = "CONTINUITY_ACCOUNTING_COMPLETE"
CASH_COMPLETE_RIGHTS_INCOMPLETE = "CASH_ACCOUNTING_COMPLETE_OTHER_RIGHTS_INCOMPLETE"
STRUCTURAL_EVENT_ACCOUNTED = "STRUCTURAL_EVENT_ACCOUNTED"
CA_COVERAGE_INCOMPLETE = "CA_COVERAGE_INCOMPLETE"
NO_EVENT_REGISTRY_INCOMPLETE = "NO_EVENT_IN_INTERVAL_BUT_REGISTRY_INCOMPLETE"

ACCOUNTING_CA_COVERAGE_INCOMPLETE = "ACCOUNTING_CA_COVERAGE_INCOMPLETE"

COVERAGE_AUTHORITATIVE = "AUTHORITATIVE_TWSE_TWT49U"

TOTAL_RETURN_STATUS = "ECONOMIC_ACCOUNTING_INCOMPLETE"
ACCOUNTING_KIND = "CONTINUITY_PRICE_ACCOUNTING"

# DATA-INTEGRITY thresholds, never tuned from returns.
#
# DISC_LO/HI: a session close ratio outside this band cannot be a normal move.
# The TWSE/TPEx daily price limit is +/-10%, so [0.80, 1.25] leaves a wide
# margin for a multi-session gap before anything is called a discontinuity.
#
# RESID_TOL: after dividing out an event's official factor, the remaining move
# must be within the daily limit. Measured over all 1351 registry events that
# land on a cached session, the residual spans exactly 0.9004 to 1.1000 -- the
# limit, inclusive -- so the bound is the regulatory limit plus a float margin,
# not a value chosen to make a check pass.
#
# Known limitation, stated rather than hidden: a mis-stated factor whose error
# is under ~10% would be absorbed by RESID_TOL, and an unregistered event whose
# price impact is under ~20% would not become a candidate at all. This guard
# catches gross unexplained discontinuities, which is what registry silence
# about a 4:1 split looks like.
DISC_LO, DISC_HI = 0.80, 1.25
RESID_TOL = 0.10 + 1e-6

def _float_repr(x):
    """Shortest guaranteed round-trip representation of a float64.

    `"%.17g"` is NOT a round-trip format. It writes 17 significant digits, but
    they need not be the correctly-rounded ones, so the text can parse back to a
    NEIGHBOURING double. Observed here while validating this builder:
    105.9331674369001 serialised as "105.93316743690011" and read back as
    105.93316743690012 -- which broke the adjustment-trace reconciliation on
    10 of 30 rows at a relative error of 1.3e-16.

    Python's `repr` is the shortest string guaranteed to round-trip, so the
    stored accounting columns reconcile bit-exactly against raw/factor after a
    CSV round trip, and the dataset hash is stable across rebuilds.

    `float(x)` first because `repr` of a numpy scalar is "np.float64(...)" on
    NumPy 2.x, which would corrupt the file.
    """
    return repr(float(x))


FLOAT_FMT = _float_repr

def read_exact(path, **kw):
    """Read a CSV with EXACT float parsing.

    `pandas.read_csv` does not round-trip float64 by default, and
    `float_precision="high"` does not either -- both parse
    "0.9675750000000001" back as 0.967575, a different double. Only
    `float_precision="round_trip"` is exact. Combined with `_float_repr` on
    write, the dataset survives a CSV round trip bit-for-bit, which is what
    makes the adjustment-trace reconciliation and the dataset hash meaningful.
    """
    return pd.read_csv(path, float_precision="round_trip", **kw)


class AccountingDataError(RuntimeError):
    """Raised instead of publishing or returning something unsound."""


# --------------------------------------------------------------------- paths
def out_dir(root=ROOT):
    return os.path.join(root, OUT_DIRNAME)


def current_dir(root=ROOT):
    return os.path.join(out_dir(root), "current")


def previous_dir(root=ROOT):
    return os.path.join(out_dir(root), "previous")


def staging_dir(root=ROOT):
    return os.path.join(out_dir(root), ".staging")


def raw_cache_dir(root=ROOT):
    return os.path.join(root, RAW_CACHE_DIRNAME)


# ------------------------------------------------------------------- digests
def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cache_digest(items):
    """The V2 cache digest semantics, exactly: for each symbol in sorted order,
    feed the symbol name then the sha256 digest of its file bytes into one
    running sha256. Identical to `eod_integrity.cache_hash`, but taking bytes
    so a reconstructed prefix can be hashed the same way.

    NOT interchangeable with the V3 dataset digest, which hashes the joined
    "symbol:hexdigest" string. Applying one method to the other's data yields a
    clean, plausible, wrong answer.
    """
    h = hashlib.sha256()
    for sym, raw in sorted(items):
        h.update(sym.encode())
        h.update(hashlib.sha256(raw).digest())
    return h.hexdigest()


def _read_cache_bytes(root=ROOT):
    d = raw_cache_dir(root)
    out = []
    for p in sorted(glob.glob(os.path.join(d, "*.csv"))):
        with open(p, "rb") as f:
            out.append((os.path.basename(p)[:-4], f.read()))
    return out


def _prefix_bytes(raw, asof):
    """Reconstruct the file as it stood when its last row was `asof`.

    This relies on a contract `refresh_data.merge_missing_rows` states and
    enforces: "Every existing line of the file is kept byte-identical (same
    order, same formatting, same line ending); new lines are inserted at their
    date position." So dropping every line dated after `asof` reproduces the
    earlier bytes exactly -- provided nothing was inserted at or before `asof`,
    which is precisely what the prefix check is testing for.
    """
    eol = b"\r\n" if b"\r\n" in raw else b"\n"
    lines = raw.split(eol)
    trailing = bool(lines) and lines[-1] == b""
    if trailing:
        lines = lines[:-1]
    if not lines:
        return raw
    header, body = lines[0], lines[1:]
    key = asof.encode()
    kept = [l for l in body if l.split(b",", 1)[0] <= key]
    return eol.join([header] + kept) + (eol if trailing else b"")


# ---------------------------------------------------------------- provenance
def raw_cache_identity(root=ROOT):
    """What the live production cache actually is, right now (section 3).

    LIVE_APPENDABLE_RAW_MARKET_DATA -- deliberately not described as a frozen
    research baseline. It advances every night by design.
    """
    items = _read_cache_bytes(root)
    if not items:
        raise AccountingDataError("no raw price cache at %s" % raw_cache_dir(root))
    rows, last = 0, ""
    for _, raw in items:
        lines = [l for l in raw.replace(b"\r\n", b"\n").split(b"\n")[1:] if l]
        rows += len(lines)
        if lines:
            last = max(last, lines[-1].split(b",", 1)[0].decode())
    return {
        "raw_price_cache_kind": "LIVE_APPENDABLE_RAW_MARKET_DATA",
        "raw_price_cache_dir": RAW_CACHE_DIRNAME.replace("\\", "/"),
        "raw_price_cache_sha256": _cache_digest(items),
        "raw_price_cache_digest_method": (
            "sha256 over, per symbol in sorted order, the symbol name followed "
            "by sha256(file bytes) -- eod_integrity.cache_hash semantics"),
        "raw_price_latest_date": last,
        "raw_price_row_count": rows,
        "raw_price_symbol_count": len(items),
        "raw_price_observed_at": _dt.datetime.now().astimezone().isoformat(
            timespec="seconds"),
    }


def anchor(root=ROOT):
    """The recorded production data anchor (sections 4 and 5).

    Deliberately separate from the code commit: a later git HEAD is not price
    data corruption, it is a deployed metadata fix. `code_commit`,
    `raw_data_anchor` and `raw_data_current_identity` are three different
    provenance dimensions and are never collapsed.
    """
    p = os.path.join(root, ANCHOR_NAME)
    if not os.path.isfile(p):
        return {"anchor_status": NO_ANCHOR,
                "anchor_reason": "no PRODUCTION_BASELINE_V2.json in this worktree"}
    try:
        with open(p, encoding="utf-8") as f:
            b = json.load(f)
        d = b["data"]
        return {
            "anchor_status": "PRESENT",
            "anchor_source": ANCHOR_NAME.replace("\\", "/"),
            "anchor_source_sha256": sha256_file(p),
            "anchor_identity": d["production_cache_aggregate_sha256"],
            "anchor_asof": str(d["production_cache_latest_date"])[:10],
            "anchor_row_count": int(d["production_cache_rows"]),
            "anchor_symbol_count": int(d["production_cache_files"]),
            # recorded, never compared against git HEAD (section 5)
            "anchor_recorded_code_commit": b.get("main_commit"),
            "anchor_frozen_at": b.get("frozen_at"),
        }
    except Exception as e:                      # noqa: BLE001
        return {"anchor_status": NO_ANCHOR,
                "anchor_reason": "anchor unreadable: %s" % e}


def prefix_integrity(root=ROOT):
    """Section 4. Classify the live cache against the anchor by PREFIX, never by
    whole-file hash: a legitimate nightly append changes the whole-file hash and
    says nothing about whether history was altered.
    """
    a = anchor(root)
    items = _read_cache_bytes(root)
    full = _cache_digest(items)
    cur = {"raw_data_current_identity": full}
    if a.get("anchor_status") != "PRESENT":
        cur.update(a)
        cur["prefix_integrity_status"] = NO_ANCHOR
        return cur

    asof = a["anchor_asof"]
    prefix_items = [(s, _prefix_bytes(raw, asof)) for s, raw in items]
    prefix = _cache_digest(prefix_items)
    advanced = any(pb != raw for (_, pb), (_, raw) in zip(prefix_items, items))

    if prefix != a["anchor_identity"]:
        status = HISTORICAL_PREFIX_DIVERGED
    elif advanced:
        status = ANCHOR_MATCH_AND_ADVANCED
    else:
        status = ANCHOR_MATCH

    cur.update(a)
    cur.update({
        "prefix_integrity_status": status,
        "reconstructed_prefix_identity": prefix,
        "prefix_rows_dropped": sum(
            len(raw.replace(b"\r\n", b"\n").split(b"\n"))
            - len(pb.replace(b"\r\n", b"\n").split(b"\n"))
            for (_, pb), (_, raw) in zip(prefix_items, items)),
        "symbol_count_now": len(items),
    })
    return cur


# -------------------------------------------------------------------- inputs
def load_sidecar(root=ROOT):
    p = os.path.join(root, SIDECAR_NAME)
    if not os.path.isfile(p):
        raise AccountingDataError("accounting CA sidecar missing: %s" % p)
    d = pd.read_csv(p, dtype={"symbol": str})
    d["event_date"] = pd.to_datetime(d["event_date"])
    d["adjustment_factor"] = d["adjustment_factor"].astype(float)
    dup = d.duplicated(["symbol", "event_date", "event_class"], keep=False)
    if dup.any():
        raise AccountingDataError(
            "registry duplicate/conflict: %d rows" % int(dup.sum()))
    if d["adjustment_factor"].isna().any() or (d["adjustment_factor"] <= 0).any():
        raise AccountingDataError("registry has a non-positive adjustment_factor")
    return d


def load_coverage(root=ROOT):
    p = os.path.join(root, COVERAGE_NAME)
    if not os.path.isfile(p):
        raise AccountingDataError("market-coverage declaration missing: %s" % p)
    d = pd.read_csv(p, dtype={"symbol": str})
    return d.set_index("symbol")


# --------------------------------------------------------------------- build
def _symbol_frame(sid, raw, events):
    """One symbol's accounting representation, point-in-time."""
    d = read_exact(raw if isinstance(raw, str) else raw)
    d["date"] = pd.to_datetime(d["date"])
    d = (d.sort_values("date").drop_duplicates("date", keep="last")
          .reset_index(drop=True))
    out = pd.DataFrame({
        "date": d["date"].dt.strftime("%Y-%m-%d"),
        "raw_open": d["open"].astype(float),
        "raw_close": d["close"].astype(float),
    })
    # ca_factor_cum(d) = product over events with event_date <= d.
    # Events on non-session dates (market-wide closures: 2019-08-09,
    # 2023-08-03, 2024-07-24/25, 2026-07-10 ...) still apply; the product runs
    # on the DATE axis, not the session axis, so the factor is in force from the
    # next session onward.
    cum = np.ones(len(out), dtype=float)
    if len(events):
        ev = events.sort_values("event_date")
        pos = np.searchsorted(d["date"].to_numpy("datetime64[ns]"),
                              ev["event_date"].to_numpy("datetime64[ns]"),
                              side="left")
        step = np.ones(len(out) + 1, dtype=float)
        for i, f in zip(pos, ev["adjustment_factor"].to_numpy(float)):
            if i < len(step):
                step[i] *= f
        cum = np.cumprod(step)[:len(out)]
    out["ca_factor_cum"] = cum
    out["accounting_open_continuity"] = out["raw_open"] / cum
    out["accounting_close_continuity"] = out["raw_close"] / cum

    # unexplained discontinuity scan
    c = out["raw_close"].to_numpy(float)
    ratio = np.full(len(c), np.nan)
    if len(c) > 1:
        ratio[1:] = c[1:] / c[:-1]
    fmap = dict(zip(events["event_date"].dt.strftime("%Y-%m-%d"),
                    events["adjustment_factor"])) if len(events) else {}
    flags = np.zeros(len(c), dtype=bool)
    for i in range(1, len(c)):
        r = ratio[i]
        if not np.isfinite(r) or (DISC_LO <= r <= DISC_HI):
            continue
        f = fmap.get(out["date"].iloc[i])
        flags[i] = not (f is not None and abs(r / f - 1.0) <= RESID_TOL)
    out["unexplained_discontinuity"] = flags
    return out


def _canonical_payload_sha256(data_dir):
    """Dataset identity. Covers ONLY the data files, so no wall-clock value can
    make the canonical identity nondeterministic (section 14)."""
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        h.update(os.path.basename(p).encode())
        with open(p, "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()


def build(root=ROOT, publish=True):
    """Manual, deterministic build. Staging -> full validation -> publish.

    Not attached to any scheduler (section 17). Fails before replacing the last
    known-good vintage (section 15).
    """
    prov = prefix_integrity(root)
    raw_id = raw_cache_identity(root)

    if prov["prefix_integrity_status"] not in PREFIX_OK:
        raise AccountingDataError(
            "refusing to build: prefix_integrity_status=%s. The raw cache's "
            "history at or before the anchor as-of date (%s) is not identical "
            "to the recorded production anchor, so this is a RESTATEMENT of "
            "history and needs an explicit re-anchoring decision, not a silent "
            "rebuild." % (prov["prefix_integrity_status"],
                          prov.get("anchor_asof")))

    side = load_sidecar(root)
    cov = load_coverage(root)
    stage = staging_dir(root)
    if os.path.isdir(stage):
        shutil.rmtree(stage)
    data_stage = os.path.join(stage, "data")
    os.makedirs(data_stage)

    by_sym = {s: g for s, g in side.groupby("symbol")}
    files = sorted(glob.glob(os.path.join(raw_cache_dir(root), "*.csv")))
    empty = pd.DataFrame({"event_date": pd.to_datetime([]),
                          "adjustment_factor": [], "event_class": []})
    n_rows, latest, flagged = 0, "", []
    for p in files:
        sid = os.path.basename(p)[:-4]
        fr = _symbol_frame(sid, p, by_sym.get(sid, empty))
        if not len(fr):
            raise AccountingDataError("%s produced no accounting rows" % sid)
        if fr["raw_open"].isna().any() or (fr["raw_open"] <= 0).any():
            raise AccountingDataError(
                "%s has missing or non-positive raw opens; a claimed-complete "
                "row may not rest on an absent benchmark open" % sid)
        fr.to_csv(os.path.join(data_stage, "%s.csv" % sid), index=False,
                  float_format=FLOAT_FMT, lineterminator="\n")
        n_rows += len(fr)
        latest = max(latest, fr["date"].iloc[-1])
        k = int(fr["unexplained_discontinuity"].sum())
        if k:
            flagged.append({"symbol": sid, "sessions": k,
                            "dates": list(fr.loc[fr["unexplained_discontinuity"],
                                                 "date"])})

    payload = _canonical_payload_sha256(data_stage)
    cov_counts = cov["ca_registry_coverage"].value_counts().to_dict()
    man = {
        "schema_version": SCHEMA_VERSION,
        "accounting_kind": ACCOUNTING_KIND,
        "is_a_model_input": False,
        "is_a_v3_promotion": False,
        "total_shareholder_return_status": TOTAL_RETURN_STATUS,
        "not_total_return_note": (
            "CONTINUITY PRICE ACCOUNTING only. Corporate-action price "
            "continuity is not complete shareholder wealth accounting for "
            "every event class; this is not 'true total return data'."),
        "generated_at": _dt.datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "builder_commit": _git(root, "rev-parse", "HEAD"),
        "builder_module": "research/accounting_continuity.py",
        "code_commit": _git(root, "rev-parse", "HEAD"),
        "corporate_action_registry": SIDECAR_NAME.replace("\\", "/"),
        "corporate_action_registry_identity": sha256_file(
            os.path.join(root, SIDECAR_NAME)),
        "corporate_action_registry_asof": str(side["event_date"].max())[:10],
        "corporate_action_registry_events": int(len(side)),
        "corporate_action_event_classes": {
            k: int(v) for k, v in side["event_class"].value_counts().items()},
        "market_coverage_declaration": COVERAGE_NAME.replace("\\", "/"),
        "market_coverage_identity": sha256_file(os.path.join(root, COVERAGE_NAME)),
        "symbol_count": len(files),
        "row_count": n_rows,
        "latest_date": latest,
        "coverage_summary": {
            "by_symbol_declaration": {k: int(v) for k, v in cov_counts.items()},
            "symbols_explicitly_incomplete": sorted(
                cov.index[cov["ca_registry_coverage"] != COVERAGE_AUTHORITATIVE]),
            "unexplained_discontinuities": flagged,
            "discontinuity_band": [DISC_LO, DISC_HI],
            "residual_tolerance": RESID_TOL,
        },
        "adjustment_semantics": (
            "ca_factor_cum(d) = prod(adjustment_factor for events with "
            "event_date <= d); accounting_*(d) = raw_*(d) / ca_factor_cum(d). "
            "Point-in-time: an interval ratio depends only on events inside the "
            "interval, so an event after the mark cannot restate it."),
        "price_semantics": {
            "raw_open": "official raw market open; the NEXT_OPEN execution benchmark",
            "raw_close": "official raw market close",
            "accounting_open_continuity":
                "accounting representation only; NEVER an executable market price",
            "accounting_close_continuity":
                "accounting representation only; NEVER an executable market price",
        },
        "output_sha256": payload,
        "output_digest_method": (
            "sha256 over, per data file in sorted order, the file name followed "
            "by sha256(file bytes); covers the data payload only, never the "
            "manifest, so wall-clock fields cannot affect dataset identity"),
    }
    man.update(raw_id)
    man.update({k: v for k, v in prov.items()})

    with open(os.path.join(stage, MANIFEST_NAME), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False, sort_keys=True)
        f.write("\n")

    _validate(stage, man, side)
    if not publish:
        return man, stage
    _publish(root, stage)
    return man, current_dir(root)


def _git(root, *a):
    import subprocess
    try:
        return subprocess.run(["git", *a], cwd=root, capture_output=True,
                              text=True, timeout=30).stdout.strip() or None
    except Exception:                           # noqa: BLE001
        return None


def _validate(stage, man, sidecar):
    """Section 15 fail-loud conditions, checked on staging before publication."""
    data = os.path.join(stage, "data")
    files = sorted(glob.glob(os.path.join(data, "*.csv")))
    if not files:
        raise AccountingDataError("output is entirely empty")
    if _canonical_payload_sha256(data) != man["output_sha256"]:
        raise AccountingDataError("manifest output_sha256 does not match staging")
    opens = 0
    for p in files:
        d = read_exact(p)
        for c in ("date", "raw_open", "raw_close", "ca_factor_cum",
                  "accounting_open_continuity", "accounting_close_continuity",
                  "unexplained_discontinuity"):
            if c not in d.columns:
                raise AccountingDataError("%s: missing column %s"
                                          % (os.path.basename(p), c))
        opens += int(d["raw_open"].notna().sum())
        # adjustment trace must reconcile exactly at stored precision
        for col, src in (("accounting_open_continuity", "raw_open"),
                         ("accounting_close_continuity", "raw_close")):
            got = d[col].to_numpy(float)
            want = d[src].to_numpy(float) / d["ca_factor_cum"].to_numpy(float)
            # bit-exact: the serialisation round-trips (see _float_repr), so
            # anything less would be hiding a real arithmetic disagreement
            if not np.array_equal(got, want):
                bad = int(np.sum(got != want))
                raise AccountingDataError(
                    "%s: adjustment trace does not reconcile for %s (%d of %d "
                    "rows)" % (os.path.basename(p), col, bad, len(got)))
        # section 11 invariant: the raw intraday open/close ratio is preserved
        r_raw = d["raw_open"].to_numpy(float) / d["raw_close"].to_numpy(float)
        r_acc = (d["accounting_open_continuity"].to_numpy(float)
                 / d["accounting_close_continuity"].to_numpy(float))
        if not np.allclose(r_raw, r_acc, rtol=1e-12, atol=0, equal_nan=True):
            raise AccountingDataError(
                "%s: adjustment does not preserve the raw intraday ratio"
                % os.path.basename(p))
    if opens == 0:
        raise AccountingDataError("benchmark opens are entirely null")
    if not man.get("output_sha256") or not man.get("raw_price_cache_sha256"):
        raise AccountingDataError("manifest/hash could not be generated")
    _assert_adjustment_trace(stage, sidecar)


def _assert_adjustment_trace(stage, sidecar):
    """Section 15: the adjustment trace must reconcile against the registry.

    Recomputes ca_factor_cum independently of the builder -- straight from the
    registry rows, per date, without the searchsorted/cumprod path -- and
    requires an exact match. This is the check that would catch an off-by-one
    in which session a factor first applies, or a factor applied twice.

    It also establishes the section 12 property directly: the value at row i is
    the product over events dated <= date_i and nothing else, so no event after
    a mark can enter that mark's value. The injection-based future-event
    invariance test lives in tests/test_accounting_continuity.py, where an
    event can actually be added and the build re-run.
    """
    by_sym = {s: g for s, g in sidecar.groupby("symbol")}
    checked = 0
    for p in sorted(glob.glob(os.path.join(stage, "data", "*.csv"))):
        sid = os.path.basename(p)[:-4]
        d = read_exact(p)
        dates = pd.to_datetime(d["date"]).to_numpy("datetime64[ns]")
        want = np.ones(len(d), dtype=float)
        ev = by_sym.get(sid)
        if ev is not None and len(ev):
            for ed, f in zip(ev["event_date"].to_numpy("datetime64[ns]"),
                             ev["adjustment_factor"].to_numpy(float)):
                want[dates >= ed] *= f
        got = d["ca_factor_cum"].to_numpy(float)
        if np.any(~np.isfinite(got)) or np.any(got <= 0):
            raise AccountingDataError("%s: ca_factor_cum has a non-positive value"
                                      % sid)
        if not np.allclose(got, want, rtol=1e-12, atol=0):
            i = int(np.argmax(np.abs(got - want)))
            raise AccountingDataError(
                "%s: adjustment trace does not reconcile at %s "
                "(stored %.17g, registry %.17g)"
                % (sid, d["date"].iloc[i], got[i], want[i]))
        checked += 1
    if not checked:
        raise AccountingDataError("adjustment trace checked nothing")


def _publish(root, stage):
    """Section 16. Validated staging replaces `current`, and the prior vintage
    is kept as `previous` for rollback and audit.

    Honest statement of the guarantee: a directory-tree swap is not atomic on
    Windows. The two renames are ordered so that the only interruption window
    leaves NO `current` directory at all, which readers treat as "not
    published" -- fail-closed, never a half-built dataset. `load()`
    additionally re-verifies `output_sha256` against the data on disk, so a
    partially-written or tampered `current` is rejected rather than consumed.
    """
    cur, prev = current_dir(root), previous_dir(root)
    if os.path.isdir(prev):
        shutil.rmtree(prev)
    if os.path.isdir(cur):
        os.rename(cur, prev)
    os.rename(stage, cur)


# ---------------------------------------------------------------------- read
def load(root=ROOT):
    """The published accounting dataset, verified against its own manifest."""
    cur = current_dir(root)
    mp = os.path.join(cur, MANIFEST_NAME)
    if not os.path.isfile(mp):
        raise AccountingDataError(
            "ACCOUNTING_CONTINUITY_DATA_V1 is not published at %s" % cur)
    with open(mp, encoding="utf-8") as f:
        man = json.load(f)
    data = os.path.join(cur, "data")
    got = _canonical_payload_sha256(data)
    if got != man["output_sha256"]:
        raise AccountingDataError(
            "published dataset does not match its manifest (%s != %s)"
            % (got[:16], man["output_sha256"][:16]))
    frames = {}
    for p in sorted(glob.glob(os.path.join(data, "*.csv"))):
        d = read_exact(p)
        d["date"] = pd.to_datetime(d["date"])
        frames[os.path.basename(p)[:-4]] = d.set_index("date")
    return man, frames


def interval_coverage(sid, entry_date, mark_date, sidecar, coverage, frames=None):
    """Section 8. Accounting completeness for the ACTUAL interval (entry, mark].

    Never collapsed to a boolean, and never inferred from registry silence.
    """
    e, m = pd.Timestamp(entry_date), pd.Timestamp(mark_date)
    declared = (coverage.loc[sid, "ca_registry_coverage"]
                if sid in coverage.index else "UNDECLARED_SYMBOL")
    authoritative = declared == COVERAGE_AUTHORITATIVE

    ev = sidecar[(sidecar["symbol"] == sid)
                 & (sidecar["event_date"] > e) & (sidecar["event_date"] <= m)]
    classes = set(ev["event_class"])

    unexplained = False
    if frames is not None and sid in frames:
        f = frames[sid]
        w = f[(f.index > e) & (f.index <= m)]
        unexplained = bool(w["unexplained_discontinuity"].any())

    if unexplained:
        status = CA_COVERAGE_INCOMPLETE
    elif not authoritative:
        # A symbol without authoritative coverage can never be proven
        # event-free, so it never reaches a COMPLETE status.
        status = (NO_EVENT_REGISTRY_INCOMPLETE if not classes
                  else CA_COVERAGE_INCOMPLETE)
    elif "EX_RIGHT" in classes:
        status = CASH_COMPLETE_RIGHTS_INCOMPLETE
    elif "CAPITAL_REDUCTION" in classes:
        status = STRUCTURAL_EVENT_ACCOUNTED
    else:
        status = CONTINUITY_ACCOUNTING_COMPLETE

    return {
        "symbol": sid,
        "entry_date": str(e)[:10],
        "mark_date": str(m)[:10],
        "coverage_status": status,
        "ca_registry_coverage": declared,
        "events_in_interval": int(len(ev)),
        "event_classes_in_interval": sorted(classes),
        "unexplained_discontinuity_in_interval": unexplained,
        "total_shareholder_return_status": TOTAL_RETURN_STATUS,
    }


def accounting_return(sid, entry_date, mark_date, frames, sidecar, coverage):
    """Section 10/11. Both price families, and no adjusted number when coverage
    is incomplete.

    Returns benchmark_open_raw and mark_close_raw always (raw market prices may
    be shown even where corporate-action accounting is incomplete), but
    `continuity_return` is None unless the interval's coverage permits it.
    """
    cv = interval_coverage(sid, entry_date, mark_date, sidecar, coverage, frames)
    f = frames.get(sid)
    e, m = pd.Timestamp(entry_date), pd.Timestamp(mark_date)
    out = dict(cv)
    out.update({"benchmark_open_raw": None, "mark_close_raw": None,
                "accounting_open_continuity": None,
                "accounting_mark_continuity": None,
                "raw_benchmark_return": None, "continuity_return": None,
                "return_status": None})
    if f is None or e not in f.index or m not in f.index:
        out["return_status"] = "PRICE_UNAVAILABLE"
        return out

    out["benchmark_open_raw"] = float(f.at[e, "raw_open"])
    out["mark_close_raw"] = float(f.at[m, "raw_close"])
    out["accounting_open_continuity"] = float(f.at[e, "accounting_open_continuity"])
    out["accounting_mark_continuity"] = float(f.at[m, "accounting_close_continuity"])
    if out["benchmark_open_raw"] > 0:
        out["raw_benchmark_return"] = (out["mark_close_raw"]
                                       / out["benchmark_open_raw"] - 1.0)

    if cv["coverage_status"] in (CA_COVERAGE_INCOMPLETE,
                                NO_EVENT_REGISTRY_INCOMPLETE):
        out["return_status"] = ACCOUNTING_CA_COVERAGE_INCOMPLETE
        return out

    # Compatible semantics on both sides: accounting open -> accounting mark.
    # Never adjusted-close / raw-open.
    if out["accounting_open_continuity"] > 0:
        out["continuity_return"] = (out["accounting_mark_continuity"]
                                    / out["accounting_open_continuity"] - 1.0)
        out["return_status"] = cv["coverage_status"]
    else:
        out["return_status"] = "PRICE_UNAVAILABLE"
    return out


# ---------------------------------------------------------------------- main
def _print_status(root):
    prov = prefix_integrity(root)
    raw = raw_cache_identity(root)
    print("=== ACCOUNTING_CONTINUITY_DATA_V1 provenance ===")
    for k in ("raw_price_cache_kind", "raw_price_cache_sha256",
              "raw_price_latest_date", "raw_price_row_count",
              "raw_price_symbol_count"):
        print("  %-36s %s" % (k, raw[k]))
    for k in ("code_commit", "anchor_identity", "anchor_asof",
              "anchor_row_count", "anchor_recorded_code_commit",
              "raw_data_current_identity", "reconstructed_prefix_identity",
              "prefix_integrity_status", "prefix_rows_dropped"):
        v = prov.get(k, _git(root, "rev-parse", "HEAD") if k == "code_commit" else None)
        print("  %-36s %s" % (k, v))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        _print_status(ROOT)
    elif cmd == "build":
        man, where = build(ROOT)
        print("published %s" % where)
        print("  prefix_integrity_status %s" % man["prefix_integrity_status"])
        print("  symbols %d rows %d latest %s"
              % (man["symbol_count"], man["row_count"], man["latest_date"]))
        print("  output_sha256 %s" % man["output_sha256"])
        print("  unexplained discontinuities: %s"
              % (man["coverage_summary"]["unexplained_discontinuities"] or "none"))
    else:
        sys.exit("usage: accounting_continuity.py [status|build]")
