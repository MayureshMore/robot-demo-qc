# Status

Updated by the lead (MM) before the weekly sync.

## Week of 2026-11-30 (updated 2026-12-03)

### Done
- On `main`: setup #1, plan #25, interfaces #26 (merged with a merge commit, D17).
- MM: loader, sample, labeling app, judge, metrics, judge runs and the evaluation code are built
  and in review (#27–#33). The judge's test run is committed (576 records; D13, D14). Review
  fixes are in #37 and #38.
- ZP: M1 is built and in review: checks, thresholds, scan and HTML report (#42–#46). The scan of
  the evaluation sample is committed for #9, with its commit tagged.
- SP: M4 and M5 are built and in review: clips, issue log, issue drafts, shift report and app
  (#34–#36, #39, #40). All review points are fixed.
- Proposed: D15 (#41, SP as P2 lead; ZP approved) and D17 (#48, merge commits instead of
  rebase-and-merge).

### Next
- SP: re-review #27, so #27 and #28 can merge; approve #41; review #48.
- ZP: re-review #29, #30 and #33 (fixes pushed); answer SP on #42 and #43 (severity columns in
  the scan, smoothing before the jerk check); review #48.
- MM: approve SP's #35, #36, #39, #40 and ZP's #46, which are reviewed and ready; ZP's #42
  once she answers SP's review there.
- All three: label the 50 episodes (#22–#24) with `demo-qc label --labeler <initials>`.
- Then the evaluation report (#9) on the sample scan and the three label files.

### Blockers
- #27 has SP's change request open; the loader and everything stacked on it wait for her
  re-review.
- HF org and W&B team are still placeholders in CLAUDE.md.

### Risks
- The evaluation needs all three label files; none exists yet.
- SP's load: P2 lead (D15) next to the P3 hardware. Whether her P1 and P5 work waits is open
  until this sync (D15).
- The camera check is not run on ArmnetBench (streaming its video stalled twice), so the
  evaluation compares six rule checks, not seven.
