<!-- Title: <type>(<scope>): <imperative summary>, e.g. feat(checks): add idle-time check -->

## What

## Why

## How tested
<!-- Commands you ran and what they printed, e.g. `pytest -q`, `pre-commit run --all-files`,
     or a scan of a named dataset at a pinned revision. -->

## Results
<!-- `results/` paths or W&B run IDs only. Never type numbers here.
     A number that is not measured yet is TODO(measure). -->

## Screenshots or GIFs
<!-- Anything visual: HTML report, clip, shift report, app. -->

## Refs
Refs #

## Workstream and owner
- Workstream: <!-- M0/M2/M3 setup, judge, evaluation (MM) · M1 checks and report (ZP) · M4/M5 issues, clips, app (SP) -->
- Owner: <!-- @MayureshMore · @zeelpatel2 · @Shradhapujari -->
- Reviewer: <!-- someone who does not own this workstream -->

## Checklist
- [ ] `pytest -q` and `pre-commit run --all-files` pass locally
- [ ] Every commit's author is the person who did that work (`git log --format='%h %an' origin/main..`)
- [ ] `CONTRIBUTIONS.md` updated
- [ ] No secrets, datasets, videos, model weights or W&B folders
- [ ] Scan CSV columns unchanged, or new ones appended at the end only
- [ ] Under about 400 changed lines, excluding generated files
