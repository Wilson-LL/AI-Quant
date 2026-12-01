# -*- coding: utf-8 -*-
"""ETF look-through: a DESCRIPTIVE view of a held ETF through the model's
scores of its constituents.

This is NOT a model prediction for the ETF and never a trade signal. The
model ranks individual stocks cross-sectionally; an ETF is deliberately
outside that scope (`universe_ranking.outside_model_scope`) and stays
NO_MODEL_OPINION everywhere. This module only answers "what does the model
currently think of the stocks this ETF holds, weighted by how much it holds?"

Constituent weights come from the issuer's official daily PCF
(申購買回清單). Only Yuanta ETFs are supported (0050, 0056, ...); any other
ticker returns status NO_PCF and the reports fall back to "模型未涵蓋".

Date semantics (verified against the live API 2026-12-01): the request
parameter `date` is the ANNOUNCEMENT date; the payload's `trandate` is the
holdings date, the previous business day. Every PCF is therefore keyed and
selected by its returned `trandate`, never by what was requested, and a PCF
whose trandate is AFTER the signal date is never used.

Network is optional and never fatal: fetched PCFs are cached under
research/etf_pcf_cache/<ticker>/<trandate>.json (gitignored, like the other
data caches); a failed fetch falls back to the cache, and an empty cache
yields status NO_PCF.
"""

import json
import os
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIRNAME = os.path.join("research", "etf_pcf_cache")

PCF_URL = "https://etfapi.yuantaetfs.com/ectranslation/api/bridge"
PCF_PARAMS = {"APIType": "ETFAPI", "CompanyName": "YUANTAFUNDS",
              "DeviceId": "null", "FuncId": "PCF/Daily", "AppName": "ETF",
              "Device": "3", "Platform": "ETF"}
FETCH_TIMEOUT_S = 15

# Weights older than this are not shown: constituents change at the
# quarterly index reviews, so a month-old file is the outer limit.
MAX_WEIGHT_AGE_DAYS = 31
# Below this share of the ETF's stock weight covered by the model, a
# weighted score would describe a different portfolio - none is shown.
MIN_COVERAGE = 0.80
TOP_N = 5


class PCFError(ValueError):
    """A PCF payload that fails validation. Never written to the cache."""


# ------------------------------------------------------------------ fetch

def fetch_raw(ticker, ann_date="", timeout=FETCH_TIMEOUT_S):
    """GET one PCF payload. `ann_date` = announcement date YYYYMMDD, or ""
    for the latest published one."""
    import requests
    params = dict(PCF_PARAMS, PageName=f"/tradeInfo/pcf/{ticker}",
                  ticker=ticker, date=ann_date)
    r = requests.get(PCF_URL, params=params, timeout=timeout,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    d = r.json()
    # the bridge may wrap the payload as {"ResultCode": 0, "Data": {...}}
    if isinstance(d, dict) and "PCF" not in d and isinstance(
            d.get("Data"), dict):
        d = d["Data"]
    return d


def parse_pcf(raw, ticker):
    """Validate a raw payload -> {ticker, trandate, weights, stock_weight_pct,
    updated}. `weights` columns: symbol, name, weight_pct (% of the fund,
    exactly as published). Raises PCFError on anything implausible."""
    if not isinstance(raw, dict):
        raise PCFError("payload is not an object")
    p = raw.get("PCF") or {}
    if str(p.get("markcd", "")).strip() != ticker:
        raise PCFError(f"payload is for {p.get('markcd')!r}, not {ticker}")
    try:
        trandate = pd.Timestamp(datetime.strptime(str(p["trandate"]),
                                                  "%Y%m%d"))
    except (KeyError, ValueError) as e:
        raise PCFError(f"bad trandate {p.get('trandate')!r}") from e
    sw = (raw.get("FundWeights") or {}).get("StockWeights") or []
    rows = []
    for x in sw:
        try:
            rows.append((str(x["code"]).strip(), str(x.get("ename") or ""),
                         float(x["weights"])))
        except (KeyError, TypeError, ValueError) as e:
            raise PCFError(f"bad stock weight row {x!r}") from e
    w = pd.DataFrame(rows, columns=["symbol", "name", "weight_pct"])
    if w.empty:
        raise PCFError("no stock weights")
    if w["symbol"].duplicated().any():
        raise PCFError("duplicate constituents")
    if ((w["weight_pct"] < 0) | (w["weight_pct"] > 100)).any():
        raise PCFError("weight outside 0-100%")
    total = float(w["weight_pct"].sum())
    if not 50.0 <= total <= 100.5:
        raise PCFError(f"stock weights sum to {total:.2f}%")
    return {"ticker": ticker, "trandate": trandate, "weights": w,
            "stock_weight_pct": total, "updated": p.get("upddate")}


# ------------------------------------------------------------------ cache

def _cache_dir(root, ticker):
    return os.path.join(root, CACHE_DIRNAME, ticker)


def _save(root, pcf, raw):
    d = _cache_dir(root, pcf["ticker"])
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, pcf["trandate"].strftime("%Y%m%d") + ".json")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False)
    os.replace(tmp, p)


def cached_trandates(ticker, root=ROOT):
    d = _cache_dir(root, ticker)
    if not os.path.isdir(d):
        return []
    out = []
    for fn in os.listdir(d):
        if fn.endswith(".json"):
            try:
                out.append(pd.Timestamp(datetime.strptime(fn[:8], "%Y%m%d")))
            except ValueError:
                continue
    return sorted(out)


def _load_cached(ticker, trandate, root):
    p = os.path.join(_cache_dir(root, ticker),
                     trandate.strftime("%Y%m%d") + ".json")
    with open(p, encoding="utf-8") as f:
        pcf = parse_pcf(json.load(f), ticker)
    if pcf["trandate"] != trandate:
        raise PCFError(f"{p} holds trandate {pcf['trandate'].date()}")
    return pcf


def load_pcf(ticker, asof, root=ROOT, fetch=False, fetch_fn=None):
    """Newest valid PCF with trandate <= asof -> (pcf or None, note).

    With fetch=True and no cached PCF for exactly `asof`, ask for the latest
    one; if that is newer than `asof` (a late rerun of an old date), ask for
    the one announced ON `asof`, whose trandate is the business day before."""
    asof = pd.Timestamp(asof).normalize()
    notes = []
    if fetch and asof not in cached_trandates(ticker, root):
        get = fetch_fn or fetch_raw
        for ann in ("", asof.strftime("%Y%m%d")):
            try:
                raw = get(ticker, ann)
                pcf = parse_pcf(raw, ticker)
                _save(root, pcf, raw)
            except Exception as e:  # noqa: BLE001 - never fatal
                notes.append(f"fetch(date={ann or 'latest'}) failed: "
                             f"{type(e).__name__}: {e}")
                continue
            if pcf["trandate"] <= asof:
                break
    for t in reversed(cached_trandates(ticker, root)):
        if t > asof:
            continue
        try:
            return _load_cached(ticker, t, root), "; ".join(notes)
        except Exception as e:  # noqa: BLE001 - skip a bad cache file
            notes.append(f"cache {t.date()} unreadable: {e}")
    return None, "; ".join(notes) or "no PCF cached"


# ------------------------------------------------------------ look-through

def lookthrough(ticker, asof, scores, book_symbols, root=ROOT, fetch=False,
                fetch_fn=None):
    """Weighted view of `ticker` through `scores` (a universe-scores frame:
    symbol, blend_score, rank). Returns a dict whose `status` is one of
    OK / NO_PCF / STALE_WEIGHTS / LOW_COVERAGE; numbers only when OK.

    Shares are % of the fund exactly as published. The weighted score and
    rank percentile are normalised over the covered constituents; the rank
    percentile uses universe_ranking's convention (rank / n, 0 = best).
    No single-stock strength band is attached on purpose: a weighted
    average is pulled toward the middle, so a band calibrated on single
    names would overstate it (0.46 would read as POSITIVE)."""
    asof = pd.Timestamp(asof).normalize()
    pcf, note = load_pcf(ticker, asof, root=root, fetch=fetch,
                         fetch_fn=fetch_fn)
    out = {"ticker": ticker, "signal_date": asof.date().isoformat()}
    if pcf is None:
        return dict(out, status="NO_PCF", detail=note)
    w = pcf["weights"]
    out.update(weight_date=pcf["trandate"].date().isoformat(),
               weight_age_days=int((asof - pcf["trandate"]).days),
               n_constituents=len(w),
               stock_weight_pct=round(pcf["stock_weight_pct"], 2))
    if out["weight_age_days"] > MAX_WEIGHT_AGE_DAYS:
        return dict(out, status="STALE_WEIGHTS")

    n = len(scores)
    s = scores[["symbol", "blend_score", "rank"]].astype(
        {"symbol": str}).drop_duplicates("symbol")
    m = w.merge(s, on="symbol", how="left")
    cov = m["blend_score"].notna()
    covered_pct = float(m.loc[cov, "weight_pct"].sum())
    out.update(n_covered=int(cov.sum()), covered_pct=round(covered_pct, 2),
               uncovered=[(r.symbol, r.weight_pct)
                          for r in m[~cov].itertuples()])
    if covered_pct / pcf["stock_weight_pct"] < MIN_COVERAGE:
        return dict(out, status="LOW_COVERAGE")

    c = m[cov]
    wt = c["weight_pct"] / c["weight_pct"].sum()
    book = set(book_symbols)
    top = m.sort_values("weight_pct", ascending=False).head(TOP_N)
    out.update(
        status="OK",
        weighted_score=round(float((wt * c["blend_score"]).sum()), 4),
        weighted_rank_pct=round(float((wt * c["rank"] / n).sum()), 4),
        in_book_pct=round(float(
            m.loc[m["symbol"].isin(book), "weight_pct"].sum()), 2),
        top=[{"symbol": r.symbol, "weight_pct": r.weight_pct,
              "rank": (int(r.rank) if pd.notna(r.rank) else None),
              "in_book": r.symbol in book} for r in top.itertuples()],
        universe_size=n)
    return out


def short_note(lt):
    """One zh-TW line for the user summaries ("" when nothing to show).
    Always says it is not a trade signal."""
    if not lt or lt.get("status") != "OK":
        return ""
    t = lt["top"][0]
    rank = f"#{t['rank']}" if t["rank"] is not None else "不在模型內"
    where = "投組內" if t["in_book"] else "未入選"
    wd = lt["weight_date"][5:].replace("-", "/")
    return (f"成分股透視（{wd} 權重，非買賣訊號）：最大成分 {t['symbol']} "
            f"佔 {t['weight_pct']:.1f}%（模型 {rank}，{where}）；"
            f"加權平均排名百分位 {lt['weighted_rank_pct']:.0%}"
            f"（0% 最強、50% 為中間）；"
            f"投組內成分股佔 {lt['in_book_pct']:.1f}%")
