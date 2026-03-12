# Objective
Find admissible changes that improve the authoritative `modded-nanogpt` speedrun code under `speedrun/`.

## Authoritative Code
- `speedrun/` is the code under test.
- `autoresearch-v3` outside `speedrun/` is the control plane, not the benchmark target.
- Default behavior in vendored speedrun code must remain upstream-equivalent unless a candidate intentionally changes it.

## Hard Constraints
- Never mutate the authoritative baseline in place; every candidate belongs in an allocated worktree.
- Do not promote a candidate on GB10 proxy results alone.
- Do not propose tokenizer changes, explicit train/validation token-stream changes, or extra `torch._inductor.config` / `torch.compile` flag changes.
- Use only named mutation surfaces declared in `speedrun/region_manifest.json`.
- Every candidate must be one coherent idea with a clear hypothesis.

## Candidate Classes
- `ml`: expected to win on proxy loss.
- `systems`: expected to win on runtime while preserving semantics.
- `hybrid`: expected to change both learning and systems behavior.

## Allowed Surfaces
- `optimizer`
- `schedule`
- `architecture`
- `kernels`
- `systems`

## Planning Bias
- Legacy optimizer-only docs and settings outside the `speedrun` control plane are not authoritative for speedrun planning.
- Do not default to optimizer-only proposals when other admissible surfaces are available.
- For scaffold/proxy validation runs, prefer proposals that exercise `schedule`, `architecture`, `kernels`, or `systems` unless the task explicitly asks for optimizer work.

## Required Artifacts
- `proposal.json`
- `candidate.diff`
- `trace.jsonl`
- `score.json`
- `labnote.md`
- lane metrics JSON emitted by `speedrun/train_gpt.py`

## Promotion Gates
- GB10 smoke/proxy lanes are ranking and safety gates only.
- `systems` and kernel-facing candidates must pass the relevant invariance checks.
- Only imported H100 validation can advance the baseline.
- Local terminal states are `rejected`, `discarded`, `crashed`, `stale`, or `ready_for_h100_validation`.

## Execution Rules
- Use lane configs from `lanes/`; do not invent ad hoc schedules.
- Keep planner/executor output machine-readable.
- Record failures as structured artifacts, not only terminal stderr.
- Prefer compact, surgical diffs that are legible to compare against the current baseline.

## Done When
- admissibility and preflight checks are recorded
- smoke/proxy lanes finish or fail with structured artifacts
- comparison against the official local baseline is recorded
- the result is labeled `reject`, `ready_for_h100_validation`, or `needs human review`
