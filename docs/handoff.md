# Handoff

Updated at the end of every session. Newest first: date, who drove, done, next, blockers.

## 2026-11-29 · driver: MM

Done
- Repo initialized. `main` holds only an empty root commit.
- `mm/chore/prototype-snapshot`: the whole prototype written before the split (44 tests
  passed). Reference only, never merged (D9).
- `mm/chore/team-setup`: CLAUDE.md, plan with owners, CODEOWNERS, PR template, CONTRIBUTIONS,
  STATUS, this file, decisions, .gitignore, .env.example, pre-commit, CI, README skeleton.

Next
- MM: create the GitHub repo, push `main`, `mm/chore/team-setup` and
  `mm/chore/prototype-snapshot`, open the setup PR, ask ZP or SP to review.
- MM: write `docs/plan.md` and show it to the team before creating issues.
- After the plan is approved: the interfaces PR first, then one branch per issue.

Blockers
- No remote yet, so nothing is pushed.
- Placeholders: GitHub org, HF org, W&B team, ZP's git email.
