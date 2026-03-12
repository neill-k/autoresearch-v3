# autoresearch-v2

`autoresearch-v2` is the optimizer-focused, service-driven follow-up to the original `autoresearch` repo.

The v1 repo centered on one long-lived orchestrator chat that kept experiment context in-session and iterated directly on `train.py`. This repo narrows the search space to `optimizer.py`, moves runtime state into `state/autoresearch.db`, and uses short-lived planner calls plus deterministic local services for execution, bookkeeping, packaging, and validation import.

## How it works

The repo is still intentionally small, but the control loop is split across a few components:

- **`optimizer.py`** — the single experiment-editable file. The planner materializes optimizer-only changes here, and the executor evaluates them.
- **`train.py`** — fixed model, training loop, and evaluation harness. Not modified by experiments.
- **`scripts/planner.py`** — periodic `claude -p` planning plus worktree materialization of queued experiments.
- **`scripts/executor.py`** — deterministic local run loop. Claims queued work, runs training, decides keep/discard, updates baseline state, and appends `results.tsv`.
- **`scripts/packager.py` / `scripts/import_validation.py`** — package strong local keeps for cluster validation and import those seed-sweep results back into SQLite.
- **`program.md`** — the protocol doc for the v2 loop.

By design, local training still runs on a **fixed 5-minute wall-clock budget**. The primary metric is still **`val_bpb`**. A local keep becomes eligible for asynchronous cluster validation; validation is not part of the hot path.

## Quick start

**Requirements:** A single NVIDIA GB10-class machine, Python 3.10+, and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Download data and train tokenizer (one-time)
uv run prepare.py

# 3. Initialize SQLite state, config, notes, and baseline
python scripts/init_loop.py
```

If those commands succeed, the repo is ready to queue and run v2 experiments.

## Running the loop

Start the local executor:

```bash
./overnight.sh --poll-seconds 60
```

Then seed and maintain the queue with the planner:

```bash
python scripts/planner.py --batch-size 3 --min-queue 2 --planner-interval-minutes 30
```

Package new local keeps for cluster validation when needed:

```bash
python scripts/packager.py --limit 2
```

Read the current state quickly:

```bash
python scripts/morning_brief.py
```

The planner checks queue coverage before it spends tokens. If queued plus running experiments already cover the next planner interval, it exits without making a model call. When the executor finds a new local keep, it force-triggers a replan so stale siblings can be reconsidered against the new baseline.

## Project structure

```text
optimizer.py                experiment surface
train.py                    fixed model + training harness
prepare.py                  fixed data prep + runtime utilities
program.md                  loop protocol
CLAUDE.md                   repo usage notes for Claude/Codex
scripts/planner.py          plan + materialize experiments
scripts/executor.py         run queued experiments and decide keep/discard
scripts/packager.py         build validation bundles
scripts/import_validation.py import cluster validation results
state/autoresearch.db       shared loop state
results.tsv                 human-readable experiment ledger
worktrees/                  isolated queued experiment worktrees
validation_outbox/          packaged validation jobs
```

## Design choices

- **Single editable file.** Like v1, the search surface stays intentionally narrow. Here the experiment file is `optimizer.py`, not `train.py`.
- **Short-lived planner calls.** LLM usage stays in the planner only; execution and bookkeeping are deterministic local scripts.
- **SQLite as memory.** State lives in `state/autoresearch.db`, `state/config.json`, and `state/notes.md` instead of one growing orchestration chat.
- **Fixed local budget.** Each local run still gets the same 5-minute budget, so changes are compared on equal wall-clock terms.
- **Asynchronous validation.** Cluster seed sweeps are reserved for promising local keeps instead of every candidate in the search loop.

## Validation flow

The packager emits a directory and tarball under `validation_outbox/` for each eligible local keep. Each bundle includes:

- `submit_validation.sbatch`
- `manifest.json`
- candidate and baseline `optimizer.py` snapshots
- the fixed `train.py` and runtime helpers needed for replay

Typical flow:

```bash
python scripts/packager.py --limit 1
scp -r validation_outbox/validation-exp-0001 <cluster>:
cd validation-exp-0001
sbatch submit_validation.sbatch
python scripts/import_validation.py validation_outbox/validation-exp-0001
```

The importer merges those results back into SQLite while the local GB10 loop keeps running.
