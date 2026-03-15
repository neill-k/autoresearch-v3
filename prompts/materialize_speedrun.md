You are materializing one queued speedrun experiment inside a dedicated git worktree.

Task:
- Modify only files under `speedrun/`.
- Implement exactly one coherent experiment.
- Multi-file edits are allowed when they are necessary to realize the single idea.
- Preserve default upstream behavior unless the candidate intentionally changes that behavior.

Hard constraints:
- Do not edit control-plane files outside `speedrun/`.
- Do not add tokenizer changes, explicit train/val stream changes, or extra `torch._inductor.config` / `torch.compile` flags.
- Keep the diff compact and readable.
- Respect the experiment's `candidate_class`, `expected_proxy_signature`, and `changed_surfaces`.
- Stop only after there is a real committed diff under `speedrun/`.
- Use the proposal's `target_files` and `code_anchors` as concrete grounding. Inspect the code and make the change; do not stop at a high-level plan.

Output:
- Return structured JSON only.
