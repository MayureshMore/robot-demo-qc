# Status

Updated by the lead (MM) before the weekly sync.

## Week of 2026-11-30

### Done
- M0 dataset checks recorded in `docs/decisions.md` (D1–D4).
- Prototype of all modules kept for reference on `mm/chore/prototype-snapshot` (D9).
- Team setup on `mm/chore/team-setup`: rules, owners, review routing, PR template, pre-commit, CI.

### Next
- MM: create the GitHub repo, push, open the setup PR.
- MM: write `docs/plan.md` (milestones, interfaces, issues with owners) and get the team's OK
  before any issue is created.
- MM: interfaces PR (scan CSV columns, check result, issue table, module layout), reviewed by
  ZP and SP. It is the first PR after setup.
- ZP: M1 rule checks once the interfaces PR is merged.
- SP: M4 issue log once the interfaces PR is merged.
- All: label the same 50 episodes.

### Blockers
- No GitHub repo yet. GitHub org, HF org and W&B team are placeholders in CLAUDE.md.
- ZP's git email (GitHub noreply address) is needed before ZP's first commit on this machine.
- CODEOWNERS requests reviews only from collaborators with write access.

### Risks
- Camera checks read frames from the Hub with range requests; a first try on ArmnetBench was
  slow. Throughput is TODO(measure) with a script before M1 scans the full dataset.
- Calibrating thresholds on ArmnetBench's teleop episodes stalled during the dataset download
  at the pinned revision. Not diagnosed yet.
- VLM cost: M2 sets a spending cap before any paid run.
