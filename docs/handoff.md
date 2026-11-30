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

Next
- MM: add ZP and SP as collaborators so they can review PR 1 and CODEOWNERS can request them.
- MM: decide labels, milestones and branch protection on `main`.
- MM: write `docs/plan.md` and show it to the team before creating issues.
- After the plan is approved: the interfaces PR first, then one branch per issue.

Blockers
- PR 1 needs a reviewer who is a collaborator (ZP or SP).
- Placeholders: HF org, W&B team, ZP's git email. GitHub: the repos live under the
  `MayureshMore` account for now.
