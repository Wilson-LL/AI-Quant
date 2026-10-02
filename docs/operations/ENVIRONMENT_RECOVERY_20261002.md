# Environment recovery — 2026-10-02

**Status: `ENVIRONMENT_RECOVERED_EXACTLY`.**

The production virtual environment was destroyed on 2026-10-02 and has been
rebuilt to the exact original versions. The rebuild reproduces the preserved
production predictions **bit-for-bit**. No model logic, data, holdings,
accounting output, checkpoint, decision book or scheduler setting was changed.

---

## 1. What was lost

`C:\Users\wilso\source\code\AI-Quant\.venv` was emptied during the workspace
consolidation of 2026-10-02.

**Cause.** `AI-Quant-prod\.venv` was a *symlink* whose target was
`AI-Quant\.venv`. `git worktree remove --force` follows symlinks that point out
of the worktree and deletes the **target's** contents, not just the link. The
prod worktree removal therefore emptied the shared environment in the canonical
root.

**Scope — environment only.** Nothing else was lost. Verified at the time:
all 26 production artifact hashes matched, SQLite `integrity_check` returned
`ok`, and `git fsck` was clean. No tracked file, checkpoint, cache entry or
report was damaged. `.venv` is not tracked by git, so the loss was invisible to
`git status`.

---

## 2. Why `requirements.txt` could not rebuild it

`requirements.txt` is **not** a production lock. It contains four unpinned
lines:

```
numpy
pandas
tqdm
twstock
```

It does not mention `torch` or CUDA at all. The real environment depends on
`torch 2.13.0.dev20260522+cu132` — a *dated nightly* build with bundled CUDA
13.2. That version string survived only as prose in a committed log
(`docs/archive/RECOVERY_AFTER_SHUTDOWN.md`, line 94).

A destroyed environment was therefore **not** faithfully rebuildable from
tracked inputs. `requirements-lock.txt` now closes that gap.

---

## 3. Recovery archaeology (read-only)

Searched: the pip HTTP cache, the pip wheel cache, bounded local paths, every
other Python environment on the machine, and committed logs.

| Priority | Source | Outcome |
|---|---|---|
| **A** | A complete archived `.venv` | **Unavailable.** No archived copy exists. The only `site-packages/torch` on disk is the one rebuilt here; the other local venvs (`brainstorm`, `hide-to-the-deep`, `image-remove-alpha`) are unrelated projects without torch. |
| **B** | Exact wheel in the local pip cache | **FOUND — used.** |
| C | An exact matching local env copy | Unavailable (same evidence as A). |
| D | Exact wheel from the nightly index | Not needed. |
| E | A compatible substitute | **Not used.** No substitution was made, so no version-drift review is required. |

Priority **B** succeeded, so priorities D and E were never reached.

**The recovered wheel.** The pip HTTP cache still held the exact nightly body at

```
C:\Users\wilso\AppData\Local\pip\cache\http-v2\3\6\a\c\e\
  36ace110969ae2983abf5ac260517d055546f17d1c39b8956c5ce9e1.body   (1831.3 MB)
```

It was materialised as
`torch-2.13.0.dev20260522+cu132-cp312-cp312-win_amd64.whl`, sha256

```
d65e9d69d7931e1ecf33c9dfb16c38e3a7f2b54818d94bd97cc5be389ea39f20
```

The base interpreter **CPython 3.12.3** was already installed at
`C:\Users\wilso\AppData\Local\Programs\Python\Python312`, so the exact
interpreter version was matched rather than approximated. The remaining
dependencies were installed at their exact original versions.

**No package was upgraded merely because a newer version exists.**

---

## 4. The wheel is now preserved durably

The nightly is not installable from PyPI and the pip cache is prunable, so the
wheel was copied to a durable archive and hash-verified:

```
C:\Users\wilso\source\AI-Quant-env-archive-20261002\
  torch-2.13.0.dev20260522+cu132-cp312-cp312-win_amd64.whl
  sha256 d65e9d69...ea39f20   (verified byte-identical to the installed wheel)
```

Three copies now exist: the archive (authoritative), the pip HTTP cache
(prunable — do not rely on it), and the installed `site-packages`.

> This archive is on the **same physical disk** and is a convenience copy, not
> disaster recovery.

---

## 5. Environment manifest

Interpreter — must be matched by hand; it is not expressible as a requirement:

```
CPython 3.12.3 (tags/v3.12.3:f6650f9, Apr  9 2024, 14:05:25) [MSC v.1938 64 bit (AMD64)]
base:   C:\Users\wilso\AppData\Local\Programs\Python\Python312\python.exe
prefix: C:\Users\wilso\source\code\AI-Quant\.venv
```

Critical versions, checked against the manifest at
`docs/archive/RECOVERY_AFTER_SHUTDOWN.md:94`:

| Package | Expected | Installed | |
|---|---|---|---|
| python | 3.12.3 | 3.12.3 | MATCH |
| torch | 2.13.0.dev20260522+cu132 | 2.13.0.dev20260522+cu132 | MATCH |
| numpy | 2.4.4 | 2.4.4 | MATCH |
| pandas | 3.0.3 | 3.0.3 | MATCH |
| CUDA (bundled) | 13.2 | 13.2 | MATCH |

**Mismatches: none.** `torch.cuda.is_available()` → `True`; NVIDIA GeForce
RTX 4060 Ti, 16380 MiB.

The complete pinned set is in **`requirements-lock.txt`** at the repo root
(23 packages). Rebuild procedure is documented in that file's header: install
the archived torch wheel first, then `-r requirements-lock.txt`.

---

## 6. Validation

All validation ran **without writing any production output**. The inference
comparison wrote only to a temporary directory; nothing under `reports/` was
created or modified.

| Check | Result |
|---|---|
| Version/CUDA matrix | **PASS** — zero mismatches (table above) |
| GPU smoke (matmul + AMP autocast) | **PASS** |
| Checkpoint load, all 7 production seeds | **PASS** — every seed `asof=2026-10-01`, val_ic 0.15761 / 0.16766 / 0.16525 / 0.16934 / 0.16298 / 0.16910 / 0.17000 |
| Full test suite (`unittest discover -s tests`) | **PASS** — `Ran 393 tests ... OK (skipped=3)` at recovery time; `skipped=2` after the §8.1 cleanup |
| `compileall` over the repo | **PASS** — clean, exit 0 |
| Import smoke, all production modules | **PASS** — 73 of 74; the one failure is pre-existing and not production (§8) |
| Entrypoint + scheduled-task path validation | **PASS** — every interpreter, script and task target resolves |
| Inference reproduction vs preserved artifacts | **PASS — bit-exact** (§7) |

Suite results were identical before and after promotion (393 tests, OK,
3 skipped).

---

## 7. Inference reproduction is bit-exact

Re-ran inference for `asof=2026-10-01` from the existing checkpoints and the
existing cached inputs, and compared against the preserved
`reports/transformer_gpu/2026-10-01_predictions.csv` (107 scored symbols).

```
score      decimal strings identical : 107 / 107
score_std  decimal strings identical : 107 / 107
float32 values bit-identical         : 107 / 107
rank correlation                     : 1.000000000000
changed ranks                        : 0 of 107
top-quintile overlap                 : 21 / 21   (changed names: none)
decision-book held names re-scored   : 22 / 22 identical
```

**On the 2.985e-09 figure.** A first comparison reported a max absolute
difference of 2.985e-09, which looked like harmless float noise. It was not
noise, and it was not a real difference either — it was an artifact of the
*comparison*: the CSV stores float32 text, and parsing it to float64 moves the
value. Two controls established this:

1. **Run-to-run control.** Three identical inference passes in the same
   environment were bit-identical (max diff exactly `0.0`), so this pipeline is
   bit-deterministic and 3e-09 could *not* be attributed to kernel
   nondeterminism.
2. **Self-comparison control.** Parsing the production file as float64 and
   comparing it against *itself* parsed as float32 reproduces 2.985e-09
   exactly — the entire discrepancy, with no second environment involved.

Comparing like with like (decimal strings, and float32 on both sides) shows
exact equality. The recovered environment reproduces production **bit-for-bit**.

Relevant flags, recorded for future reference: `cudnn.benchmark=False`,
`cudnn.deterministic=False`, `matmul.allow_tf32=False`, `cudnn.allow_tf32=True`,
deterministic algorithms not enforced.

---

## 8. Known issues

These are pre-existing or consolidation side effects, not environment defects.
They were reported rather than repaired during the recovery itself, which was
scoped to the environment. Items 1 and 4 were fixed in the follow-up cleanup of
2026-10-02; items 2 and 3 remain open and harmless.

1. ~~**P1 — three tests are now permanently skipped.**~~ **RESOLVED
   2026-10-02.** One of the three was skipping *only* because it hardcoded the
   removed `-prod` path, so it passed vacuously while the suite reported `OK`.
   The production root is now resolved structurally from the test file's own
   location, and `TestProductionUntouched` runs and passes against the
   canonical root (3 tests, no skips). `test_7` additionally now asserts that
   at least one legacy artifact was actually hashed, so it can no longer prove
   nothing by skipping past missing files. No assertion was weakened.

   The remaining two skips are **intentional and correct**: both require the
   research-only `research/data_cache_v3`, which is deliberately absent from
   production and must stay absent. The raw cache is present — only the V3 half
   of each guard is unsatisfied. Skip count is now 2, not 3.

2. **P2 — `research/bootstrap_7seed.py` cannot be imported.** It has no
   `if __name__ == "__main__"` guard and does its work at module level, so
   importing it tries to read
   `reports/transformer_gpu/panels/SCHED_A8_seeds7_full.csv.gz`. That panel now
   exists only in `AI-Quant-oldroot-archive-20261002`; the canonical
   `panels/` directory is empty. Nothing references this module — it is a closed
   research one-shot. The failure is `FileNotFoundError` on a data file, not a
   library problem.

3. **P3 (cosmetic) — 10 stale console-script shims.** The environment was built
   as `.venv-recovery` and promoted by rename. Windows `.exe` entry-point shims
   embed an absolute path, so `pip.exe`, `torchrun.exe`, `f2py.exe` and seven
   others still point at the old directory and silently do nothing.
   **`python.exe` and `pythonw.exe` are unaffected** — they are copies of the
   base interpreter, and they are the only things production invokes
   (`.venv\Scripts\python.exe <script>`). Use `python -m pip`, which works and
   correctly reports the new prefix. `pyvenv.cfg`'s `command =` line likewise
   still records the original `.venv-recovery` creation path; it is
   informational, Python ignores it, and it was left truthful rather than
   edited.

4. ~~**P1 — the runbook named a deleted directory as authoritative.**~~
   **RESOLVED 2026-10-02.** `DAILY_OPERATION_RUNBOOK.md` still described the
   two-worktree layout: it told the operator to run production from
   `-prod`, called the canonical root "research-only", and pointed
   `my_holdings.csv`, the intraday tasks and the intraday SQLite DB at the
   removed directory. All of it now names the single canonical root, with the
   established holdings semantics stated explicitly (mutable user state;
   accounting must never modify it; the approved 9-position file is canonical;
   holdings changes do not require rewriting `PRODUCTION_BASELINE_V2`). The
   stale `-prod` comment in `research/intraday_collector/postclose.bat` was
   corrected too — comment only; its structural `cd /d "%~dp0..\.."` was not
   touched.

   Remaining mentions of the old path are historical by intent: the incident
   account in this document, the cautionary `.venv` row in the runbook, and a
   docstring in `tests/test_paper_accounting.py` recording where the
   blunt-substring-ban trap has fired. None directs an operator anywhere.

---

## 9. Safeguard

**No worktree may share a `.venv` by symlink or junction.**

Current state: exactly one worktree (the canonical root) and its `.venv` is a
**real directory** — not a link, no target. The trap is absent.

Before any `git worktree remove`:

1. Check `.venv` inside the worktree. If it is a symlink or junction,
   **delete the link itself first**, then remove the worktree.
2. Prefer giving each worktree its own real `.venv`.
3. Treat *any* symlink pointing out of a worktree the same way.

Also documented in `.worktrees/README.md`.

---

## 10. Rebuild procedure

```bat
cd C:\Users\wilso\source\code\AI-Quant
C:\Users\wilso\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
.venv\Scripts\python.exe -m pip install ^
  "C:\Users\wilso\source\AI-Quant-env-archive-20261002\torch-2.13.0.dev20260522+cu132-cp312-cp312-win_amd64.whl"
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Then verify before trusting it:

```bat
.venv\Scripts\python.exe -c "import torch,numpy,pandas,sys;print(sys.version.split()[0],torch.__version__,numpy.__version__,pandas.__version__,torch.version.cuda,torch.cuda.is_available())"
.venv\Scripts\python.exe -m unittest discover -s tests
```

Expected: `3.12.3 2.13.0.dev20260522+cu132 2.4.4 3.0.3 13.2 True`, and
`Ran 393 tests ... OK (skipped=2)`. The two skips are the research-only V3
cross-checks described in §8.1; any other skip means something is wrong.
