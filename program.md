# autoresearch-v2

This project is an experiment in autonomous optimizer research. The system should improve `optimizer.py` through disciplined iteration, but unlike v1 it does that through a planner/executor service loop instead of a single long-lived orchestrator chat.

Note: the repo now also contains a vendored `speedrun/` control plane for the live NanoGPT race. That path now has a planner/executor service through local GB10 promotion to `ready_for_h100_validation`; importing remote H100 validation is still the remaining authority step.

## Operating model

The v2 loop is split across four responsibilities:

- **planner** — periodic `claude -p` batch planning plus worktree materialization
- **executor** — local deterministic experiment runner and keep/discard gate
- **packager** — builds validation bundles for strong local keeps
- **importer** — merges cluster validation results back into SQLite

The planner is the only component that should spend model tokens. Runtime state, recent evidence, queued work, and baseline tracking live in `state/autoresearch.db`.

### Required steady state
Whenever possible, maintain exactly this service pattern:

- **1 executor** polling for queued experiments
- **1 planner cadence** keeping enough queued work ahead of the executor
- **0 or 1 packager/importer passes** running on demand

Do not turn the main chat session into the hot path. Use it to inspect state, adjust prompts or scripts, and recover the system when needed.

## Setup
When starting a fresh run, work through these steps:

1. **Read the in-scope files**:
   - `README.md` — repository context
   - `CLAUDE.md` — repo usage guidance
   - `optimizer.py` — the only experiment-editable file
   - `train.py` — fixed model, training loop, and evaluation harness
   - `prepare.py` — fixed data prep/runtime utilities; read-only
2. **Verify data exists**: check that `~/.cache/autoresearch/` contains the prepared dataset and tokenizer. If not, run `uv run prepare.py`.
3. **Initialize bookkeeping**: run `python scripts/init_loop.py`.
   - ensures `results.tsv` has the correct header
   - creates `state/config.json` and `state/notes.md` if missing
   - initializes `state/autoresearch.db`
   - records the current git `HEAD` as the starting baseline if no baseline exists yet
4. **Seed the queue**: run `python scripts/planner.py --batch-size 3 --min-queue 2 --planner-interval-minutes 30`.
5. **Start the executor**: run `./overnight.sh --poll-seconds 60` or `python scripts/executor.py --poll-seconds 60`.
6. **Start validation support as needed**:
   - `python scripts/packager.py --limit 2`
   - `python scripts/import_validation.py <package_dir>`

## Experimentation constraints
Each local experiment runs on a single GB10 machine. The training script uses a **fixed 5-minute wall-clock budget** (excluding startup/compilation overhead).

The executor sets these environment variables for every run:

- `OPTISEARCH_EXPERIMENT_DESCRIPTION` — short human-readable description of the experiment
- `OPTISEARCH_EXPERIMENT_STATUS` — set to empty string `""` for normal runs

The experiment command is:

```bash
OPTISEARCH_EXPERIMENT_DESCRIPTION="<description>" OPTISEARCH_EXPERIMENT_STATUS="" uv run train.py > run.log 2>&1
```

### What planned experiments CAN do
- Modify `optimizer.py`
- Change optimizer internals, update rules, preconditioning, schedules, or optimizer helper code inside `optimizer.py`

### What planned experiments CANNOT do
- Modify `train.py` or `prepare.py`
- Install new packages or add dependencies
- Change the evaluation harness
- Make multi-file experiment changes
- Bundle multiple unrelated ideas into one experiment

**Goal**: achieve the lowest local `val_bpb`.

**Secondary metrics**: `num_steps` and peak memory are tracked for analysis, but `val_bpb` is the decision metric for the local loop.

## Service roles

### Planner
The planner should:
1. inspect recent experiments, stale work, backlog ideas, config, notes, and validation summaries from SQLite
2. propose a small batch of optimizer-only experiments
3. materialize each approved experiment in an isolated git worktree
4. commit only the `optimizer.py` change for that queued experiment

### Executor
The executor should:
1. claim exactly one queued experiment at a time
2. skip experiments whose baseline is already stale
3. run `uv run train.py` in the experiment worktree
4. parse `run.log`
5. decide `keep`, `discard`, `crash`, or `stale`
6. append the result to `results.tsv`
7. update the baseline in SQLite when a new keep lands
8. mark queued siblings from the old baseline as stale and trigger a forced replan

### Packager
The packager should:
1. find local keeps that are validation-eligible and not yet packaged
2. write a replay bundle under `validation_outbox/`
3. include candidate and baseline optimizer snapshots plus a Slurm script

### Importer
The importer should:
1. read a completed validation package
2. import per-seed results into SQLite
3. mark the package and experiment as `validated`, `validation_failed`, or `imported`

## Output format
When training finishes, `run.log` should contain a summary like this:

```text
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

Extract the key metrics with:

```bash
grep "^val_bpb:\|^num_steps:\|^peak_vram_mb:" run.log
```

If that output is empty, inspect the crash details with:

```bash
tail -n 50 run.log
```

## Logging results
Every completed local experiment must be logged in `results.tsv` as tab-separated data.

Header:

```text
commit	val_bpb	num_steps	memory_gb	status	description
```

Columns:
1. git commit hash (short, 7 chars) for the experiment worktree commit
2. `val_bpb` achieved — use `0.000000` for crashes
3. `num_steps` completed — empty for crashes if no parsed value exists
4. peak memory in GB, rounded to one decimal place
5. status: `keep`, `discard`, `crash`, or `stale`
6. short description of what the experiment tried

SQLite is the system of record; `results.tsv` is the human-readable ledger.

## The orchestration loop
Run the loop until manually interrupted:

1. Ensure there is a current baseline in SQLite.
2. Keep enough queued experiments ahead of the executor for the next planner interval.
3. Materialize queued experiments from the current baseline only.
4. Let the executor claim and run one experiment at a time.
5. Compare the result against the experiment's planned baseline.
6. If the experiment is a local keep, advance the baseline and stale old queued siblings.
7. Package eligible keeps for cluster validation.
8. Import validation results when packages return.
9. Repeat.

## Evaluation guidance
- Lower `val_bpb` is better.
- Prefer clean, isolated optimizer changes over stacked ideas.
- If results are ambiguous, prefer simpler changes.
- Use cluster validation only after a candidate becomes a local keep.
- Keep baseline bookkeeping exact so the planner is always reasoning from the right parent commit.

## Timeout and crash handling
- A local run should take about 5 minutes plus startup/eval overhead.
- If a run does not emit the final summary, treat it as a crash.
- If the baseline advances while an experiment is still queued or running, mark the old experiment stale instead of comparing it to the new baseline.
- Do not let crash recovery turn into a different experiment; fix the implementation mistake or discard the idea.

## Never-stop rule
Once the services are running, do not ask for manual approval before every new experiment. Keep the local loop autonomous, and use the interactive chat only for setup, inspection, debugging, or strategy changes.
