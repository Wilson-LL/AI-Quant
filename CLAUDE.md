# AI-Quant — instructions for agents

## Privacy and public repository policy

**AI-Quant is a PUBLIC GitHub repository** (github.com/Wilson-LL/AI-Quant).
Anything committed or pushed is world-readable, and may be cached or indexed
even after it is deleted.

Real user portfolio information must never be committed, pushed, or embedded
in tracked files. Prohibited:

- actual share counts
- actual acquisition costs and cost basis
- actual portfolio composition (which symbols the user holds or has traded)
- broker and account information
- actual transaction records
- copies or excerpts of `my_holdings.csv`
- portfolio-specific runtime reports containing private information

All documentation examples, test fixtures and demonstration portfolios must
use **explicitly fictional data**. Never derive a test fixture or an example
from the user's real holdings. Refer to a real holdings file by its SHA-256,
never by its contents.

Keep actual holdings and private portfolio outputs gitignored. These are
private and must stay out of git:

| path | contents |
|---|---|
| `my_holdings.csv` | the user's real positions (mutable runtime state) |
| `reports/user_holdings/` | holdings overlays (shares, cost, weights) |
| `reports/user_actions/` | next-session plans and summaries for the real portfolio |
| `reports/operations/holdings_provenance/` | archived copies of real holdings files |

**Before every commit and push**, inspect the staged changes and the outgoing
commits (content AND commit messages) for private financial information:

```sh
git diff --cached                      # before committing
git log -p origin/main..HEAD           # before pushing
```

Look for: real symbol + share count + cost combinations, the user's broker or
account names, statements of what the user holds or traded, and any excerpt
of the private paths above. Also check that no private path is staged
(`git status --porcelain`).

**If private information is detected, stop before committing or pushing** and
report it to the user. Do not "fix forward" by pushing first.

These rules apply to all branches, agents, research reports, test files,
documentation and generated artifacts.
