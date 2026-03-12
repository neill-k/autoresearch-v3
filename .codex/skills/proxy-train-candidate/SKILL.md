---
name: proxy-train-candidate
description: Use when running or reviewing GB10 smoke/proxy speedrun lanes for a candidate and baseline pair.
---

# Proxy Train Candidate

Use this skill for local speedrun execution through `ready_for_h100_validation`.

## Workflow
1. Read `AGENTS.md` for promotion rules.
2. Read the relevant lane config under `lanes/`.
3. Run the authoritative lane entrypoint via `uv run python scripts/run_speedrun_lane.py <lane> ...` or the control-plane executor.
4. Capture machine-readable artifacts:
   - lane metrics JSON
   - `trace.jsonl`
   - `score.json`
   - `labnote.md`
5. Compare candidate and baseline only within the same lane profile.
6. Treat GB10 as a ranking oracle, not baseline truth.

## Output Contract
- Record the lane name, commits, and measured summary.
- State whether the run is smoke-only, short proxy, or long proxy.
- Do not claim baseline advancement from local results.
