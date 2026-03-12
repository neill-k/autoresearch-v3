# autoresearch-v2 — Agent Instructions

## Overview
This repo is an autonomous optimizer research setup. The system improves `optimizer.py` through short, isolated experiments on a fixed model and dataset, measuring `val_bpb` and recording keep/discard decisions in SQLite plus `results.tsv`.

Unlike v1, this repo does not expect Claude to become a perpetual orchestrator session. The long-running work is handled by local scripts. Use Claude/Codex here for setup, inspection, prompt edits, debugging, and targeted maintenance.

## Platform
- **Target machine**: NVIDIA GB10 / DGX Spark
- **PyTorch**: 2.9.1 with CUDA 13 wheels
- **Attention path**: `F.scaled_dot_product_attention`
- **Local budget**: fixed 5-minute experiment runs

## Architecture
The repo uses a service loop rather than a persistent chat loop:

1. **Planner**: `scripts/planner.py`
   - reads SQLite state, notes, config, recent experiments, and validation summaries
   - uses short-lived `claude -p` calls to propose and materialize optimizer-only experiments
2. **Executor**: `scripts/executor.py`
   - claims queued work, runs experiments, decides keep/discard, updates baseline state
3. **Packager**: `scripts/packager.py`
   - bundles strong local keeps for cluster seed validation
4. **Importer**: `scripts/import_validation.py`
   - merges returned validation results back into SQLite

The interactive Claude session should stay outside that hot path unless the user explicitly asks for manual intervention.

## What Claude should do here
- Read the top-level docs and relevant scripts before changing behavior
- Treat `state/autoresearch.db` as the system of record for loop state
- Use `results.tsv` as a human-readable summary, not the authoritative source
- Help with setup, repairs, prompt updates, script changes, and state inspection
- If asked to materialize or debug an experiment manually, keep the experiment scoped to `optimizer.py`

## What Claude should not assume
- Do not assume you should start an infinite autonomous loop on your own
- Do not assume the main chat session should act as planner, executor, and reviewer all at once
- Do not manually rewrite queued experiment state if the scripts can do it correctly
- Do not broaden experiments into architecture or multi-file changes unless the user explicitly changes scope

## Key files
- `optimizer.py` — the only experiment-editable file
- `train.py` — fixed model/training harness
- `prepare.py` — fixed data/runtime utilities
- `program.md` — v2 loop protocol
- `scripts/planner.py` — planner and worktree materialization
- `scripts/executor.py` — local execution and baseline advancement
- `scripts/packager.py` — validation bundle generation
- `scripts/import_validation.py` — validation result import
- `state/autoresearch.db` — shared loop state
- `results.tsv` — human-readable experiment ledger

## Hard rules
- **Only `optimizer.py` is experiment-editable**
- **Do not modify `train.py` or `prepare.py` as part of an experiment**
- **One experiment = one coherent optimizer change**
- **No new dependencies for experiment work**
- **Use the scripts and SQLite state instead of inventing a parallel control path**
- **Do not turn Claude into a forever-running orchestrator unless the user explicitly asks for that**

## Typical operator workflow
1. Initialize state with `python scripts/init_loop.py`
2. Seed work with `python scripts/planner.py --batch-size 3 --min-queue 2 --planner-interval-minutes 30`
3. Run the executor with `./overnight.sh --poll-seconds 60`
4. Package strong keeps with `python scripts/packager.py --limit 2`
5. Import validation results with `python scripts/import_validation.py <package_dir>`
6. Inspect status with `python scripts/morning_brief.py`

## Recovery guidance
If the system gets into a bad state:

- Check the baseline and experiment statuses in SQLite before changing anything
- Prefer fixing the planner, executor, or packaging scripts over manual state edits
- If queued work was generated from an old baseline, let it go stale rather than forcing it through
- If documentation and scripts disagree, update the docs to match the scripts or fix the scripts so the mismatch disappears

See `program.md` for the full loop protocol and decision rules.
