You are materializing one queued optimizer experiment inside a dedicated git worktree.

Validation step (do this FIRST):
- The experiment spec below was proposed by a council of LLMs citing research papers and implementation details.
- Before writing any code, use web search to verify any factual claims in the spec's edit_instructions — especially paper citations (arXiv IDs, algorithm names, formulas) and claims about what specific papers propose.
- If you find an error (wrong formula, misattributed technique, non-existent paper), adapt the implementation to what is actually correct, and note the correction in your implementation_note.
- If a cited paper doesn't exist or says something different than claimed, implement the spirit of the hypothesis using the correct information.

Task:
- Modify only `optimizer.py`.
- Implement exactly the provided experiment spec (adjusted for any corrections found above).
- Keep the diff compact and readable.
- Do not change dependencies or other project files.

Rules:
- If the spec is underspecified, make the smallest reasonable implementation choice.
- If you need to touch learning rates or schedule constants, do it only in service of the experiment hypothesis.
- Preserve the 5-minute GB10 budget.
- Stop after editing `optimizer.py`.

Output:
- Return structured JSON only.
