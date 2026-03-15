# autoresearch-v3 — Agent Instructions

## Overview
This repo contains two autonomous experiment loops sharing the same SQLite state and git repo:

1. **Legacy optimizer loop** — improves `optimizer.py` through short, isolated experiments on a fixed model, measuring `val_bpb`. This loop is largely dormant.
2. **Speedrun control plane** — the active focus. Finds admissible improvements to vendored `modded-nanogpt` code under `speedrun/`, targeting the live NanoGPT speedrun race. Candidates are validated through tiered proxy lanes on GB10 before promotion to H100 validation.

Long-running work is handled by local scripts. Use Claude/Codex here for setup, inspection, prompt edits, debugging, and targeted maintenance.

## Platform
- **Target machine**: NVIDIA GB10 / DGX Spark
- **PyTorch**: 2.9.1 with CUDA 13 wheels
- **Attention path**: `F.scaled_dot_product_attention`
- **Speedrun planner agent**: Codex with gpt-5.4 (configured in `state/config.json`)

## Speedrun Control Plane

### Mutation surfaces
Candidates may touch any surface declared in `speedrun/region_manifest.json`:
- **optimizer** — update rules, parameter tables, optimizer-local schedules
- **schedule** — step budgets, validation cadence, stage boundaries, MTP/batch/seq-len schedules
- **architecture** — model topology, attention layout, embeddings, gates, forward pass
- **kernels** — Triton kernels, fused ops, transpose helpers (`speedrun/triton_kernels.py`)
- **systems** — communication ordering, sparse comms, data loading, async runtime

### Candidate classes
- `ml` — expected to win on proxy loss
- `systems` — expected to win on runtime while preserving semantics
- `hybrid` — changes both learning and systems behavior

### Lane-based validation
Candidates progress through tiered proxy lanes defined in `lanes/*.yaml`:
- `gb10_smoke` → `gb10_proxy_short` → `gb10_proxy_long` (for ml/hybrid)
- `gb10_smoke` → `gb10_proxy_short` (for systems)

GB10 lanes are ranking and safety gates only. **Only imported H100 validation can advance the baseline.**

### Architecture
1. **Planner**: `scripts/speedrun_loop.py`
   - reads SQLite state, config, recent experiments, and baseline
   - uses council-based agent planning (`scripts/agent_cli.py`) with claude/codex/gemini
   - proposes candidates and materializes them in isolated git worktrees
2. **Executor**: `scripts/speedrun_loop.py` (same loop, executor phase)
   - claims queued work, runs lane sequences via `scripts/run_speedrun_lane.py`
   - decides promotion/discard/crash based on lane metrics
3. **Lane runner**: `scripts/speedrun_lane.py`
   - builds torchrun commands from lane configs
   - manages env overrides, CUDA runtime paths, metrics collection
4. **Admissibility**: `scripts/admissibility.py`
   - validates candidate diffs against allowed surfaces and forbidden paths
5. **Metrics**: `scripts/speedrun_metrics.py`
   - inspects and validates lane output metrics

### Promotion gates
- Local terminal states: `rejected`, `discarded`, `crashed`, `stale`, `ready_for_h100_validation`
- GB10 proxy results are necessary but not sufficient
- `systems` and kernel candidates must pass invariance checks

### Hard rules
- **Never mutate the authoritative baseline in place** — every candidate belongs in a worktree
- **Do not promote on GB10 proxy results alone**
- **No tokenizer changes, explicit train/val token-stream changes, or extra `torch._inductor.config` / `torch.compile` flag changes**
- **Use only named mutation surfaces from `speedrun/region_manifest.json`**
- **One candidate = one coherent idea with a clear hypothesis**
- **Use lane configs from `lanes/`; do not invent ad hoc schedules**

## Legacy Optimizer Loop
The v2 optimizer loop still exists but is not the active focus:

1. **Planner**: `scripts/planner.py` — proposes optimizer-only experiments via `claude -p`
2. **Executor**: `scripts/executor.py` — claims queued work, runs experiments, decides keep/discard
3. **Packager**: `scripts/packager.py` — bundles strong local keeps for cluster validation
4. **Importer**: `scripts/import_validation.py` — merges validation results back into SQLite

Legacy constraints: only `optimizer.py` is experiment-editable; `train.py` and `prepare.py` are fixed.

## Key files

### Speedrun
- `speedrun/` — vendored modded-nanogpt code (the benchmark target)
- `speedrun/train_gpt.py` — the main training script under optimization
- `speedrun/triton_kernels.py` — custom Triton kernels
- `speedrun/region_manifest.json` — declares allowed mutation surfaces and anchors
- `scripts/speedrun_loop.py` — combined planner/executor service loop
- `scripts/speedrun_lane.py` — lane config loading and torchrun command building
- `scripts/speedrun_db.py` — speedrun SQLite schema and workspace management
- `scripts/speedrun_metrics.py` — lane metrics inspection and validation
- `scripts/admissibility.py` — candidate diff validation
- `scripts/agent_cli.py` — multi-agent council (claude/codex/gemini) planning interface
- `lanes/*.yaml` — proxy lane configurations (smoke, short, long)
- `prompts/planner_speedrun.md` — speedrun planner prompt
- `prompts/materialize_speedrun.md` — speedrun materialization prompt
- `overnight_speedrun.sh` — launcher for speedrun loop
- `AGENTS.md` — speedrun candidate constraints and promotion rules

### Shared
- `state/autoresearch.db` — shared SQLite state for both loops
- `state/config.json` — runtime config (agent backends, lane sequences, thresholds)
- `state/notes.md` — operator notes
- `worktrees/` — isolated git worktrees for experiment candidates

### Legacy
- `optimizer.py` — legacy experiment-editable file
- `train.py` — legacy fixed training harness
- `prepare.py` — legacy fixed data/runtime utilities
- `program.md` — v2 loop protocol
- `results.tsv` — human-readable experiment ledger

## What Claude should do here
- Read `AGENTS.md` and `speedrun/region_manifest.json` before proposing speedrun changes
- Treat `state/autoresearch.db` as the system of record for loop state
- Help with setup, repairs, prompt updates, script changes, and state inspection
- Respect the distinction between speedrun and legacy loop contexts
- Use the scripts and SQLite state instead of inventing a parallel control path

## What Claude should not assume
- Do not assume you should start an infinite autonomous loop on your own
- Do not assume the main chat session should act as planner, executor, and reviewer all at once
- Do not manually rewrite queued experiment state if the scripts can do it correctly
- Do not default to optimizer-only proposals when the speedrun loop has broader surfaces available
- Do not turn Claude into a forever-running orchestrator unless the user explicitly asks for that

## Typical operator workflows

### Speedrun loop
1. Initialize: `python scripts/init_speedrun_loop.py`
2. Run: `./overnight_speedrun.sh --poll-seconds 60 --batch-size 2`
3. Or supervised: use tmux scripts under `scripts/start_speedrun_tmux.sh`

### Legacy loop
1. Initialize: `python scripts/init_loop.py`
2. Seed work: `python scripts/planner.py --batch-size 3 --min-queue 2`
3. Run executor: `./overnight.sh --poll-seconds 60`
4. Package keeps: `python scripts/packager.py --limit 2`
5. Import validation: `python scripts/import_validation.py <package_dir>`
6. Inspect: `python scripts/morning_brief.py`

## Recovery guidance
- Check baseline and experiment statuses in SQLite before changing anything
- Prefer fixing the planner, executor, or lane scripts over manual state edits
- If queued work was generated from an old baseline, let it go stale
- If documentation and scripts disagree, update the docs to match the scripts or fix the scripts
