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

Output:
- Return structured JSON only.
