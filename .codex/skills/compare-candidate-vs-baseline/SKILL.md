---
name: compare-candidate-vs-baseline
description: Use when deciding whether a speedrun candidate should be discarded or promoted to ready_for_h100_validation based on proxy artifacts.
---

# Compare Candidate vs Baseline

Use this skill after proxy artifacts exist for both candidate and baseline.

## Workflow
1. Read `AGENTS.md` for the class-specific promotion rules.
2. Load `score.json`, candidate lane summaries, and baseline lane summaries.
3. For `ml` and `hybrid` candidates, compare validation loss first and reject runtime catastrophes.
4. For `systems` candidates, require runtime improvement and reject excessive loss regression.
5. Preserve the exact local terminal state:
   - `discarded`
   - `crashed`
   - `ready_for_h100_validation`

## Output Contract
- State the comparison lane.
- Record the measured deltas.
- State the promotion decision and why.
