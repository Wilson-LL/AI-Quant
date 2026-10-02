# WORKSPACE CONSOLIDATION + HOLDINGS CANONICALIZATION — 2026-10-02

```
TRAINING_HISTORY     = KEEP_ALL_HISTORY          (closed by user decision; A7 not run)
WORKSPACE            = CONSOLIDATED (structure complete, validation 15 BLOCKED)
5_SESSION_ACCEPTANCE = 0_OF_5                    (blocked, see P0-1)

P0-1  OPEN   C:\Users\wilso\source\code\AI-Quant\.venv was emptied during
             worktree removal. NO DATA LOST. The GPU environment cannot be
             faithfully rebuilt from tracked inputs. STOPPED, not repaired.
```

---

## 1. Approved canonical holdings

```
path   C:\Users\wilso\source\code\AI-Quant\my_holdings.csv
mtime  2026-10-02 11:24:52
bytes  279
SHA256 8eb3bc30f9b4aad0ce247851479b627dbd259c8ad625588621dbcb851a4ec876
```

Position table omitted from the committed record: share counts and costs
are private. The canonical file is identified by the SHA-256 above.

9 positions. 2308 and 2454 exited; 2357 halved.

## 2. Superseded holdings, archived not merged

```
11-position file  SHA256 17253467b09c9b9a46c320abd0af798a2ba20983b132b8b39091ec74d9f4c9d0
                  mtime 2026-09-13 16:37:59, 327 bytes
```

Both files preserved under `reports/operations/holdings_provenance/`:
`my_holdings_PRE_CANONICALIZATION_20260913_11pos.csv` and
`my_holdings_CANONICAL_20261002_9pos.csv`. **No merge was performed.**

## 3. Corrected holdings acceptance semantics

The old rule required `my_holdings.csv` to equal the
`canonical_holdings_sha256` frozen in `PRODUCTION_BASELINE_V2.json`. Wrong
invariant: the user trades by hand, so holdings are *supposed* to change, and
that rule turns every genuine trade into an acceptance failure — or pushes
someone into rewriting a frozen baseline until it records nothing.

Replaced with the narrower permanent property:

> **ACCOUNTING AND REPORTING MUST NEVER MUTATE USER HOLDINGS.**

The check hashes holdings **before** the accounting run, runs it, and requires
the hash afterwards to be byte-identical — the same before/after technique
already used for the legacy ledger. Baseline agreement is now **information
only**, logged as `holdings_matches_historical_baseline` ∈ {`YES`,
`NO_EXPECTED_AFTER_TRADES`, `NO_BASELINE`}, never a pass condition.
`PRODUCTION_BASELINE_V2.json` is never rewritten and stays a frozen historical
record.

The log gains `holdings_sha256` and `holdings_matches_historical_baseline`.
Existing rows untouched.

## 4. Focused test results — 29/29 pass

| requirement | test | result |
|---|---|---|
| holdings may differ from the historical baseline | `test_1_holdings_may_differ_from_the_historical_baseline` | PASS — still PASS overall, drift reported as `NO_EXPECTED_AFTER_TRADES` |
| acceptance passes if the user changed holdings first | `test_2_acceptance_passes_when_the_user_changed_holdings_first` | PASS |
| acceptance **fails** if the run itself changes holdings | `test_3_acceptance_fails_if_the_run_itself_changes_holdings` | PASS — `PA.write` monkeypatched to append a row mid-run; verdict FAIL, `counts_towards_acceptance` False |
| no accounting code writes `my_holdings.csv` | `test_8_no_accounting_module_writes_holdings` | PASS |
| the frozen baseline is never rewritten | `test_4_the_baseline_file_is_never_rewritten` | PASS |

Test 3 matters most: it proves the invariant *bites* rather than merely being
asserted.

Live confirmation on the real production tree:

```
[PASS] HOLDINGS_UNCHANGED  my_holdings.csv byte-identical before and after the
                           accounting run (8eb3bc30f9b4)
holdings in force: 8eb3bc30f9b4  (matches frozen historical baseline:
                   NO_EXPECTED_AFTER_TRADES -- information only)
VERDICT: PASS
```

## 5. Holdings-dependent outputs regenerated

Determined from code, not assumption. Holdings-reading production modules:
`holdings.py`, `user_holdings_overlay.py`, `user_next_session_plan.py`,
`simplified_reports.py`, `universe_ranking.py`, `eod_integrity.py`,
`intraday_advisor/refresh_execution_prices.py`.

**No retrain, no new inference.** Regenerated from the existing 2026-10-01
model and decision book:

```
research\user_holdings_overlay.py --strategy blend50_band10
  -> 9 positions (0 short), 6 in book, 3 HIGH priority
research\user_next_session_plan.py --nightly --allow-current-book-recovery
  -> RECOVERY_PLAN_GENERATED, signal 2026-10-01, intended execution 2026-10-02
```

`--allow-current-book-recovery` is the documented manual re-issue path: the
plan is re-issued from the standing book with the signal date preserved, and is
labelled RECOVERY, because nothing new arrived from the market — only holdings
changed.

`eod_integrity`'s hard-block outcome is **identical** under both holdings files:
2207 is the only integrity failure on 2026-10-01 and is held in neither, so
`data_integrity.csv`, the decision book, scores and weights are untouched by
the holdings change. Verified rather than assumed.

## 6. Proof the model book is unchanged

All twelve model/book/ledger artifacts **byte-identical** before and after:

```
2026-10-01_predictions.csv                   a688ca26ae9d84d8
2026-10-01_target_book.csv                   833e3df2899506f9
2026-10-01_metrics.json                      1595e36aa8714c2e
2026-10-01_data_integrity.csv                9bfcc2685719f4b5
2026-10-01_blend50_band10_decision_book.csv  3b533c77d25a122f
2026-10-01_blend50_universe_scores.csv       d3f3af72923b5b5f
2026-10-01_blend50_band10.csv                581b85818d3ce638
2026-10-01_blend50.csv                       0f11110b05cc8cc9
2026-10-01_d12.csv                           8c872e25e5cc915d
2026-10-01_tf.csv                            138e342a68fd165e
daily_manifest.json                          525fdabe3cdbdcdd
PAPER_LEDGER.csv                             6d687eede8da55f8
```

In the user action plan, `model_rank`, `model_score`, `model_target_weight` and
`model_action` are identical on **all 33 common rows**. Only position-aware
actions moved:

| symbol | before | after | why |
|---|---|---|---|
| 2308 | `HOLD_LONG` | `WATCH_LONG` | no longer held |
| 2454 | `REDUCE_LONG` | `OPEN_LONG_EXISTING_TARGET` | no longer held; model still wants it |
| 2357 | `REDUCE_LONG` | `HOLD_LONG` | reduced position now within target instead of over |
| 2883 | `HOLD_LONG` | `REDUCE_LONG` | share count unchanged; **portfolio weight** rose because total value fell |
| 6446 | `ADD_LONG` | `HOLD_LONG` | same reason |

The last two are the overlay being portfolio-relative: removing 2308/2454 and
halving 2357 changes every position's weight share. Correct behaviour, worth
naming so it is not mistaken for drift.

## 7. Pre-migration worktree map

One repository, five worktrees, common git dir `AI-Quant/.git`:

| path | HEAD | branch | role |
|---|---|---|---|
| `AI-Quant` | `1858cdb` | `research/v17-production-audit-and-holdings` | **PRIMARY**, owns `.git/` |
| `AI-Quant-prod` | `5dcabc6` | `main` | production |
| `AI-Quant-research` | `6ed8644` | `research/v2-rebaseline` | research |
| `AI-Quant-release` | `b51bac4` | `release/eod-integrity-ops` | release |
| `AI-Quant-eodfix` | `7609da8` | `fix/eod-cache-gap-integrity` | closed fix |

Plus `AI-Quant-backups` (not a worktree) and 14 branches.

## 8. Migration actions actually taken

```
 1  archived the old root's divergent runtime state (reports, checkpoints,
    intraday_cache, data_cache)        -> AI-Quant-oldroot-archive-20261002  352 MB
 2  archived research's unique state (data_cache_v3 17.7 MB, model_audit
    735.7 MB, per_seed 323.1 MB)       -> AI-Quant-archive-20261002        1,076 MB
 3  committed prod's tracked work on main                         -> 5dcabc6
 4  git -C AI-Quant-prod switch --detach            # frees the main branch
 5  git -C AI-Quant checkout -- <5 dirty files>     # archived first
 6  git -C AI-Quant switch main                     # primary now on main
 7  robocopy /MIR prod -> AI-Quant for the glob-sensitive families
    (reports\paper_trading, transformer_gpu, operations, user_actions,
     user_holdings, research\data_cache, checkpoints) + /E for intraday_cache
     and daily_diffs; my_holdings copied
 8  verified all 26 production hashes BEFORE destroying the source  -> 0 mismatches
 9  git worktree remove --force  x4  (prod, research, release, eodfix)
10  git worktree repair ; git worktree prune
11  repointed both scheduled tasks to AI-Quant
12  created .worktrees\ + .git/info/exclude entry
```

**Step 4 was chosen over remove-then-switch deliberately**: detaching frees
`main` while leaving every file in place, so the runtime state never existed
only as a staging copy.

**Step 7 used `/MIR`, not `/E`, for a specific reason.** The old root carried
25+ dated artifacts prod did not have (33 decision books vs prod's 8, 33
prediction files vs 7). Those would have poisoned glob-based "latest book"
selection in `inference_transformer_eod`, `paper_trading._prev_book`,
`blended_decision_book` and `universe_ranking`, and inflated the paper ledger's
rebalance count. Mirroring was the only way to make the destination exactly
prod's authoritative set. The extras are in the archive.

### Backups: deliberately NOT moved

`PRODUCTION_BASELINE_V2.json` records
`data.immutable_v2_copy = C:\Users\wilso\source\code\AI-Quant-backups\eod_cache_data_baseline_v2_20260921\data_cache`.
Moving the directory would break a provenance reference inside a frozen
baseline I am instructed not to rewrite. `AI-Quant-backups` (13 MB) therefore
stays where it is — this is the documented "unique unresolved state" exception
B16 allows. It is not a worktree and holds no production runtime state.

### Absolute paths: no change required

`research/intraday_collector/postclose.bat`'s only mention of
`AI-Quant-prod` is a `REM` comment; the script resolves its own repo root.
`daily_ops.bat` is self-locating (`cd /d "%~dp0"`), calls
`.venv\Scripts\python.exe` **relatively** at 14 sites, and neither user BAT
contains any absolute sibling path. Historical audit reports were left
untouched.

## 9. Final directory shape

```
C:\Users\wilso\source\code\
    AI-Quant\                  <- the only normal operational root, branch main
        .git\  .venv\  .worktrees\   checkpoints\  docs\  reports\
        research\  tests\
        daily_ops.bat  morning_execution_plan.bat  my_holdings.csv
        dataset_transformer_eod.py  inference_transformer_eod.py
        train_transformer_eod.py  model.py  requirements.txt
    AI-Quant-backups\          <- referenced by the frozen baseline; see above

C:\Users\wilso\source\                      (outside source\code)
    AI-Quant-archive-20261002\          1,076 MB  archive of convenience
    AI-Quant-oldroot-archive-20261002\    352 MB  archive of convenience
```

**No sibling worktrees remain.** Both archives are on the same physical disk and
are explicitly **not** disaster-recovery backups.

## 10. Final main HEAD

```
C:/Users/wilso/source/code/AI-Quant  5dcabc655b1c942d5e34244a60ad0884a3cf15b8  [main]
git worktree list -> 1 entry        git fsck -> clean       14 branches intact
```

## 11. Runtime-state hashes, before vs after — 26 of 26 MATCH

```
prod_HEAD                 5dcabc655b1c942d5e34244a60ad0884a3cf15b8   MATCH
branch                    main                                        MATCH
my_holdings               8eb3bc30f9b4aad0ce247851479b627db...        MATCH
raw_cache_identity        2e032460be51ada578223416c0da912d4...        MATCH
raw_cache_files           110                                         MATCH
latest_market_date        2026-10-01                                  MATCH
accounting_output_sha256  5ccc0b90f052956da56c58fb44ec72889...        MATCH
accounting_asof           2026-10-01                                  MATCH
PAPER_LEDGER              6d687eede8da55f8f71234a0bdac01342...        MATCH
daily_manifest            525fdabe3cdbdcdd8e00d23a9e4c48249...        MATCH
8 decision books          all                                         MATCH
7 prediction files        all                                         MATCH
n_snapshot_books          212                                         MATCH
```

Re-verified again after the worktree removals: still 0 mismatches. 110
data-cache files, 110 accounting data files, 7 checkpoints, 212 snapshot books.

## 12. Scheduler paths, before vs after

| task | before | after |
|---|---|---|
| `AIQuant-IntradayCollector` | `AI-Quant-prod\.venv\Scripts\python.exe AI-Quant-prod\research\...` | `AI-Quant\.venv\Scripts\python.exe AI-Quant\research\...` |
| `AIQuant-IntradayPostClose` | `AI-Quant-prod\research\intraday_collector\postclose.bat` | `AI-Quant\research\intraday_collector\postclose.bat` |

Times, triggers and principal unchanged. Both next fire 2026-10-05 (08:54 /
13:40). Neither references any stale sibling path.
**The collector's executable does not currently exist on disk — see P0-1.**

## 13. Production test result — items 15 BLOCKED

| validation item | result |
|---|---|
| 1 sole normal active root | PASS |
| 2 `git branch --show-current == main` | PASS |
| 3 HEAD == pre-migration prod HEAD | PASS (`5dcabc6`) |
| 4 canonical holdings SHA256 | PASS (`8eb3bc30…`) |
| 5 raw cache identity unchanged | PASS (`2e032460…`) |
| 6 latest market date unchanged | PASS (2026-10-01) |
| 7 model predictions unchanged | PASS |
| 8 decision-book stocks unchanged | PASS |
| 9 decision-book target weights unchanged | PASS |
| 10 legacy `PAPER_LEDGER` unchanged | PASS |
| 11 `ACCOUNTING_CONTINUITY_DATA_V1` unchanged | PASS |
| 12 accounting manifest/hash valid | PASS |
| 13 intraday SQLite integrity | PASS — `quick_check ok`, `integrity_check ok`, 233,287 quotes / 211,583 bars / 59 runs / 31,798 quality events |
| 14 scheduled tasks point to AI-Quant | PASS |
| **15 production tests all pass** | **BLOCKED — needs the venv (P0-1)** |
| 16 compileall | PASS (parse-only, system Python 3.12, exit 0, no output) |
| 17 daily_ops static/path smoke | PASS (self-locating, 14 relative venv calls, 0 absolute sibling paths) |
| 18 no unexpected sibling worktrees | PASS |

No fresh daily retrain was run as a smoke test.

## 14. P0 / P1 / P2

### P0-1 — OPEN. `.venv` contents deleted. STOPPED, not repaired.

**What happened.** `AI-Quant-prod\.venv` was a **symbolic link** whose target was
`AI-Quant\.venv`. `git worktree remove --force AI-Quant-prod` deleted prod's
tree and followed that link, deleting the **target's** contents rather than the
link itself. `AI-Quant\.venv` is now an empty directory, mtime 14:39 — the
moment the removals ran.

**Blast radius — environment only, no data.** Re-verified after the fact: every
production hash still matches (26 of 26), 110 data-cache files, 110 accounting
data files, 7 checkpoints, 212 snapshot books, SQLite `integrity_check ok`, git
`fsck` clean, 14 branches intact. `.venv` is the only empty directory in the
entire tree.

**Why I did not rebuild it.** `requirements.txt` lists only
`numpy, pandas, tqdm, twstock` — **no torch, no CUDA**. The GPU stack
(`torch 2.13.0.dev20260522+cu132`, a dated nightly) was installed out of band
and survives only as a string in a committed log. So:

- `pip install -r requirements.txt` would **not** restore the GPU environment;
- that exact nightly may no longer be hosted;
- any substitute torch version risks changing model numerics, which this phase
  forbids outright.

Rebuilding is therefore a decision about model-behaviour risk, not a repair I
may improvise. **Stopped here for your call.**

**What is blocked until it is resolved:** the production test suite (item 15),
`daily_ops.bat`, the Monday 08:54 collector task, and the 5-session acceptance
trial.

### P1

2. The old root's 2026-10-01 outputs genuinely diverged from prod's — its
   `PAPER_LEDGER.csv` is `a0b6e17f…` vs prod's `6d687eed…`, and its decision
   book `ae88cf79…` vs prod's `3b533c77…`, because branch
   `research/v17-…` predates the `model_horizon_sessions` column. Both are in
   the archive. Consolidation removes the ability to run production from a
   research branch by accident, which is most of its practical value.
3. The acceptance log's two existing rows are preserved byte-for-byte and
   neither counts toward the trial — see §16.

### P2

4. A stale `intraday.sqlite.collector.lock` from 08:54 persists after the
   collector exits.
5. `requirements.txt` does not pin the GPU stack. Fixing that is the obvious
   prophylactic against a repeat of P0-1, but it is out of this phase's scope.

## 15. Final daily user workflow

```
NIGHT / POST-CLOSE      cd C:\Users\wilso\source\code\AI-Quant
                        daily_ops.bat

NEXT TRADING MORNING    morning_execution_plan.bat

USER READS              reports\user_actions\latest_live_execution_summary.md
```

`AI-Quant-prod` no longer needs to be remembered. The accounting acceptance
tools are temporary engineering validation, not daily user commands; during the
trial they may be run manually as
`research\accounting_continuity.py build` then
`research\accounting_acceptance_check.py`.

## 16. Acceptance status

```
5_SESSION_ACCEPTANCE = 0_OF_5
```

The acceptance log keeps both existing rows, unedited:

| row | signal | verdict | classification |
|---|---|---|---|
| 1 | 2026-09-24 | PASS | pre-deployment baseline dry run — not a trial session |
| 2 | 2026-10-01 | PASS | **`PRE_CANONICALIZATION_PASS`** |

Row 2 was observed while production still held the stale 11-position holdings
while the user's real holdings were already the 9-position file. It remains
valid evidence for accounting prefix advancement
(`ANCHOR_MATCH_AND_ADVANCED`), selection invariance, cost accounting and legacy
preservation — but it does **not** count toward the operational trial. No past
log row was edited or deleted; this interpretation lives here, in documentation.

The fresh trial starts at **0/5** and cannot begin until P0-1 is resolved.

---

**STOPPED FOR REVIEW on P0-1.**
