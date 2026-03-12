---
name: write-experiment-labnote
description: Use when summarizing a speedrun candidate's hypothesis, diff surface, measurements, and outcome into a concise lab note.
---

# Write Experiment Labnote

Use this skill after an experiment has produced structured artifacts.

## Workflow
1. Read `proposal.json`, `score.json`, and `trace.jsonl`.
2. Summarize the hypothesis in one short paragraph.
3. List the candidate class, changed surfaces, and baseline/candidate commits.
4. Summarize the most important measured result from the completed lanes.
5. End with the terminal state and next action.

## Output Contract
- Keep the note concise and operator-readable.
- Prefer measured facts over speculation.
- Do not omit crash or rejection reasons.
