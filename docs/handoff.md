# Handoff

Updated at the end of every session. Newest first: date, who drove, done, next, blockers.

## 2026-11-29 · driver: MM

Done
- Repo initialized. `main` holds only an empty root commit.
- `mm/chore/prototype-snapshot`: the whole prototype written before the split (44 tests
  passed). Reference only, never merged (D9).
- `mm/chore/team-setup`: CLAUDE.md, plan with owners, CODEOWNERS, PR template, CONTRIBUTIONS,
  STATUS, this file, decisions, .gitignore, .env.example, pre-commit, CI, README skeleton.

- Private repo `MayureshMore/robot-demo-qc` created; `main` and both branches pushed.
- Setup PR opened: https://github.com/MayureshMore/robot-demo-qc/pull/1

- GitHub settings: ZP and SP invited with write access; labels `owner:*`, `ws:*`, `type:*`,
  `blocked`; milestones M0–M5 (no due dates; the plan has day counts, not a start date).
- Branch protection on `main` was refused: GitHub requires Pro (or a public repo) for it on a
  private repo. `main` is protected by convention only until that changes.

Next
- ZP and SP: accept the repo invitations; one of them reviews PR 1.
- MM: choose GitHub Pro, a public repo, or convention-only protection for `main`.
- MM: write `docs/plan.md` and show it to the team before creating issues.
- After the plan is approved: the interfaces PR first, then one branch per issue.

Blockers
- PR 1 needs a review from ZP or SP after they accept the invitation.
- No branch protection on `main` (plan limit, see above).
- Placeholders: HF org, W&B team, ZP's git email. GitHub: the repos live under the
  `MayureshMore` account for now.
