---
name: speedrun-admissibility-check
description: Use when evaluating whether a modded-nanogpt speedrun candidate is benchmark-admissible and which invariance checks are required.
---

# Speedrun Admissibility Check

Use this skill when a task asks whether a candidate may proceed through the local speedrun ladder.

## Workflow
1. Read `AGENTS.md` for the durable benchmark contract.
2. Read `speedrun/region_manifest.json` to map changed files to allowed mutation surfaces.
3. Run `uv run python scripts/admissibility.py --baseline-ref <baseline> --candidate-ref <candidate>`.
4. If the candidate touches `systems`, require `uv run python scripts/golden_stream_test.py ...`.
5. If the candidate touches `kernels`, require `uv run python scripts/golden_numeric_test.py ...`.
6. Report one of:
   - admissible
   - inadmissible
   - needs human review

## Output Contract
- Summarize changed surfaces.
- State every failed rule explicitly.
- Name the required follow-up checks before proxy execution.
