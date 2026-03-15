from __future__ import annotations

import json
import os
import re
import signal
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

COUNCIL_MEMBERS = ("claude", "codex", "gemini")
COUNCIL_ROUNDS = 2
COUNCIL_LOG_DIR = Path(__file__).resolve().parent.parent / "state" / "council_logs"
COUNCIL_ARCHIVE_DIR = Path(__file__).resolve().parent.parent / "state" / "council_archive"


def _claude_base_cmd(model: str | None) -> list[str]:
    cmd = ["claude", "-p", "--dangerously-skip-permissions"]
    if model:
        cmd += ["--model", model]
    return cmd


def _claude_timeout_seconds() -> int:
    value = os.getenv("AGENT_TIMEOUT_SECONDS", "5400")
    return max(1, int(value))


def _council_timeout_seconds() -> int:
    value = os.getenv("COUNCIL_TIMEOUT_SECONDS", "5400")
    return max(1, int(value))


def _truncate_middle(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    marker = "\n\n...[snip]...\n\n"
    head = max(0, int(max_chars * 0.65) - len(marker) // 2)
    tail = max(0, max_chars - head - len(marker))
    return f"{text[:head].rstrip()}{marker}{text[-tail:].lstrip()}"


def _compact_transcript_digest(transcript: list[dict[str, dict[str, str | None]]]) -> str:
    per_response_chars = max(400, int(os.getenv("COUNCIL_TRANSCRIPT_RESPONSE_CHARS", "1400")))
    parts: list[str] = []
    for entry in transcript:
        parts.append(f"### Round {entry['round']}")
        for name, text in entry["responses"].items():
            if text:
                parts.append(f"**{name.upper()}**:\n{_truncate_middle(text, per_response_chars)}")
            else:
                parts.append(f"**{name.upper()}**: (failed to respond)")
        parts.append("")
    return "\n".join(parts).strip()


# ---------------------------------------------------------------------------
# Hardened subprocess runner — belt-and-suspenders timeout via process group kill
# ---------------------------------------------------------------------------

def _run_with_hard_timeout(
    cmd: list[str], *, cwd: Path, input: str | None = None, timeout: int,
) -> subprocess.CompletedProcess[str]:
    """Run a command with a hard timeout that kills the entire process group."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    killed = threading.Event()

    def _kill_group():
        killed.set()
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass

    timer = threading.Timer(timeout, _kill_group)
    timer.start()
    try:
        stdout, stderr = proc.communicate(input=input)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait()
        raise
    finally:
        timer.cancel()

    if killed.is_set():
        raise subprocess.TimeoutExpired(cmd, timeout, output=stdout, stderr=stderr)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


# ---------------------------------------------------------------------------
# JSON runners (structured output for final proposals)
# ---------------------------------------------------------------------------

def run_claude_json(
    prompt: str,
    *,
    cwd: Path,
    schema: dict,
    model: str | None = None,
    timeout_seconds: int | None = None,
) -> dict:
    cmd = _claude_base_cmd(model)
    cmd += ["--output-format", "json", "--json-schema", json.dumps(schema)]
    result = _run_with_hard_timeout(
        cmd,
        cwd=cwd,
        input=prompt,
        timeout=timeout_seconds or _claude_timeout_seconds(),
    )
    payload = json.loads(result.stdout)
    if isinstance(payload, dict):
        structured = payload.get("structured_output")
        if isinstance(structured, dict):
            return structured
    if isinstance(payload, dict):
        return payload
    raise ValueError("claude JSON response was not an object")


def run_codex_json(
    prompt: str,
    *,
    cwd: Path,
    schema: dict,
    model: str | None = None,
    sandbox: str = "read-only",
    timeout_seconds: int | None = None,
) -> dict:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", prefix="codex_schema_", delete=False) as sf:
        sf.write(json.dumps(schema))
        schema_path = sf.name
    with tempfile.NamedTemporaryFile(suffix=".json", prefix="codex_output_", delete=False) as of:
        output_path = of.name
    try:
        cmd = [
            "codex", "exec",
            "-c", 'approval_policy="never"',
            "--disable", "use_linux_sandbox_bwrap",
            "--skip-git-repo-check",
            "--output-schema", schema_path,
            "-o", output_path,
        ]
        if sandbox == "danger-full-access":
            cmd.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            cmd += ["--sandbox", sandbox]
        if model:
            cmd += ["--model", model]
        _run_with_hard_timeout(
            cmd,
            cwd=cwd,
            input=prompt,
            timeout=timeout_seconds or _council_timeout_seconds(),
        )
        return json.loads(Path(output_path).read_text())
    finally:
        for p in (schema_path, output_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def run_agent_json(
    prompt: str,
    *,
    cwd: Path,
    schema: dict,
    backend: str | None = None,
    model: str | None = None,
    sandbox: str = "read-only",
    timeout_seconds: int | None = None,
) -> dict:
    selected = (backend or os.getenv("AGENT_BACKEND") or "claude").strip().lower()
    if selected == "codex":
        return run_codex_json(
            prompt,
            cwd=cwd,
            schema=schema,
            model=model,
            sandbox=sandbox,
            timeout_seconds=timeout_seconds,
        )
    if selected == "claude":
        return run_claude_json(
            prompt,
            cwd=cwd,
            schema=schema,
            model=model,
            timeout_seconds=timeout_seconds,
        )
    if selected == "gemini":
        return _run_gemini_json(prompt, cwd=cwd, schema=schema)
    raise ValueError(f"unknown agent backend: {selected}")


def _extract_json(text: str) -> dict:
    """Extract a JSON object from text that may contain markdown fences or prose."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found in response")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    break
    raise ValueError("no valid JSON object found in response")


def _run_gemini_json(prompt: str, *, cwd: Path, schema: dict) -> dict:
    augmented = (
        prompt
        + "\n\nIMPORTANT: Return ONLY valid JSON matching this schema, with no markdown fences or extra text:\n"
        + json.dumps(schema, indent=2)
    )
    cmd = [
        "gemini",
        "-p", augmented,
        "-o", "json",
        "-y",
        "--model", "gemini-2.5-pro",
    ]
    result = _run_with_hard_timeout(cmd, cwd=cwd, timeout=_council_timeout_seconds())
    return _extract_json(result.stdout)


# ---------------------------------------------------------------------------
# Text runners (free-form discussion for council rounds)
# ---------------------------------------------------------------------------

def _run_claude_text(prompt: str, *, cwd: Path) -> str:
    cmd = _claude_base_cmd(planner_model()) + ["--output-format", "text"]
    result = _run_with_hard_timeout(cmd, cwd=cwd, input=prompt, timeout=_council_timeout_seconds())
    return result.stdout.strip()


def _run_codex_text(prompt: str, *, cwd: Path) -> str:
    with tempfile.NamedTemporaryFile(suffix=".txt", prefix="codex_disc_", delete=False) as of:
        output_path = of.name
    try:
        cmd = [
            "codex", "exec",
            "--disable", "use_linux_sandbox_bwrap",
            "--skip-git-repo-check",
            "--sandbox", "read-only",
            "--dangerously-bypass-approvals-and-sandbox",
            "-o", output_path,
        ]
        _run_with_hard_timeout(cmd, cwd=cwd, input=prompt, timeout=_council_timeout_seconds())
        return Path(output_path).read_text().strip()
    finally:
        try:
            os.unlink(output_path)
        except OSError:
            pass


def _run_gemini_text(prompt: str, *, cwd: Path) -> str:
    cmd = [
        "gemini",
        "-p", prompt,
        "-o", "text",
        "-y",
        "--model", "gemini-2.5-pro",
    ]
    result = _run_with_hard_timeout(cmd, cwd=cwd, timeout=_council_timeout_seconds())
    return result.stdout.strip()


_TEXT_RUNNERS = {
    "claude": _run_claude_text,
    "codex": _run_codex_text,
    "gemini": _run_gemini_text,
}

_JSON_RUNNERS = {
    "claude": lambda prompt, *, cwd, schema: run_claude_json(prompt, cwd=cwd, schema=schema, model=planner_model()),
    "codex": lambda prompt, *, cwd, schema: run_codex_json(prompt, cwd=cwd, schema=schema),
    "gemini": _run_gemini_json,
}


# ---------------------------------------------------------------------------
# Council deliberation (2 rounds of discussion → coordinator merge)
# ---------------------------------------------------------------------------

def _run_parallel_text(prompts: dict[str, str], *, cwd: Path,
                       log_path: Path | None = None) -> dict[str, str | None]:
    """Run text prompts for multiple members in parallel, logging each as it finishes."""
    results: dict[str, str | None] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(_TEXT_RUNNERS[name], prompt, cwd=cwd): name
            for name, prompt in prompts.items()
            if name in _TEXT_RUNNERS
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                text = future.result()
                results[name] = text
                if log_path:
                    _log(log_path, f"### {name.upper()}\n\n{text}\n\n")
                print(f"council: {name} finished")
            except Exception as e:
                print(f"council member {name} failed: {e}")
                results[name] = None
                if log_path:
                    _log(log_path, f"### {name.upper()}\n\n(failed to respond: {e})\n\n")
    return results


def _round_prompt(member: str, round_num: int, original_prompt: str,
                  transcript: list[dict[str, dict[str, str | None]]]) -> str:
    """Build the prompt a council member sees for a given round."""
    lines: list[str] = []
    science_framing = (
        "You are participating in a scientific research council. The objective is to discover genuinely new "
        "optimizer science — not to recombine known techniques, but to push the frontier of what is known "
        "about training neural networks efficiently. Think like a researcher: form hypotheses grounded in "
        "theory, identify gaps in the current literature, and propose experiments that could yield novel insights."
    )
    web_search_instruction = (
        "IMPORTANT: Use web search to look up recent optimizer research before forming your proposals. "
        "Search arXiv, Semantic Scholar, ChinaXiv, and any other sources for recent work on "
        "preconditioning, momentum, adaptive updates, orthogonalization, learning rate schedules, "
        "and related optimizer techniques. Cite what you find."
    )
    if round_num == 1:
        lines.append(original_prompt)
        lines.append(
            f"\n\n{science_framing}\n\n"
            "You are one member of a council of three frontier LLMs (Claude, Codex/GPT, Gemini) "
            "deliberating on what optimizer experiments to propose next.\n"
            f"{web_search_instruction}\n\n"
            "This is ROUND 1 of 2. Present your initial analysis and experiment ideas in free-form text.\n"
            "Be specific about what you'd propose and why. Refer to the baseline code and experiment history above.\n"
            "Do NOT return JSON yet — this is a discussion round."
        )
    else:
        lines.append(f"{science_framing}\n\n")
        lines.append(f"You are {member.upper()} in a council of three frontier LLMs.\n")
        lines.append("This is ROUND 2 of 2 — the FINAL discussion round.\n")
        lines.append("Here is a compact planner context digest:\n")
        lines.append(_truncate_middle(original_prompt, int(os.getenv("COUNCIL_ROUND_CONTEXT_CHARS", "16000"))))
        lines.append("\n\n--- DISCUSSION SO FAR (CONDENSED) ---\n")
        lines.append(_compact_transcript_digest(transcript))
        lines.append(
            f"\n{web_search_instruction}\n\n"
            "Review the other members' Round 1 proposals. "
            "If another member cited a paper or technique you're unfamiliar with, search for it to verify and assess it. "
            "Critique, build on, or challenge their ideas. "
            "Identify points of agreement and disagreement. "
            "Refine your own proposals in light of the discussion.\n\n"
            "IMPORTANT: This is the final round. Before finalizing your recommendations:\n"
            "- Verify any factual claims (paper citations, algorithm details, implementation specifics) via web search.\n"
            "- If you find errors in claims from Round 1, explicitly correct them.\n"
            "- State clearly which experiments you most strongly advocate for and why.\n"
            "- Note any consensus that emerged and any strong dissents.\n"
            "Do NOT return JSON — the coordinator will synthesize after this round."
        )
    return "\n".join(lines)


def _init_council_log(planner_run_id: int) -> Path:
    """Create and return the path to a new council log file."""
    COUNCIL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = COUNCIL_LOG_DIR / f"council-run-{planner_run_id}-{ts}.md"
    log_path.write_text(f"# Council Deliberation — Planner Run {planner_run_id}\n\n")
    return log_path


def _log(log_path: Path, text: str) -> None:
    with open(log_path, "a") as f:
        f.write(text)


def _archive_council_log(log_path: Path) -> Path:
    """Copy the finished council log into the archive directory."""
    COUNCIL_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    dest = COUNCIL_ARCHIVE_DIR / log_path.name
    shutil.copy2(log_path, dest)
    return dest


def run_council(prompt: str, *, cwd: Path, schema: dict,
                planner_run_id: int) -> tuple[dict[str, dict | None], Path]:
    """Run a 2-round council deliberation and return final JSON proposals + log path."""
    log_path = _init_council_log(planner_run_id)
    ts_start = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    _log(log_path, f"Started: {ts_start}\n\n")

    transcript: list[dict] = []

    # --- Discussion rounds (free-form text, logged live) ---
    for round_num in range(1, COUNCIL_ROUNDS + 1):
        _log(log_path, f"---\n\n## Round {round_num}\n\n")
        print(f"council: starting round {round_num}/{COUNCIL_ROUNDS}")

        prompts = {
            name: _round_prompt(name, round_num, prompt, transcript)
            for name in COUNCIL_MEMBERS
        }
        responses = _run_parallel_text(prompts, cwd=cwd, log_path=log_path)

        round_entry = {"round": round_num, "responses": responses}
        transcript.append(round_entry)

    # --- Final JSON proposals (structured output, parallel) ---
    _log(log_path, "---\n\n## Final Proposals (JSON)\n\n")
    print("council: collecting final JSON proposals")

    final_prompt_suffix = (
        "\n\n--- COMPACT COUNCIL DISCUSSION DIGEST ---\n"
    )
    final_prompt_suffix += _compact_transcript_digest(transcript)
    final_prompt_suffix += (
        "\nBased on the full council discussion above, now produce your final structured JSON proposal. "
        "Incorporate insights from all rounds of deliberation."
    )
    full_final_prompt = prompt + final_prompt_suffix

    json_results: dict[str, dict | None] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(_JSON_RUNNERS[name], full_final_prompt, cwd=cwd, schema=schema): name
            for name in COUNCIL_MEMBERS
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                result = future.result()
                json_results[name] = result
                _log(log_path, f"### {name.upper()} (JSON)\n\n```json\n{json.dumps(result, indent=2)}\n```\n\n")
                print(f"council: {name} JSON proposal ready")
            except Exception as e:
                print(f"council member {name} JSON proposal failed: {e}")
                json_results[name] = None
                _log(log_path, f"### {name.upper()} (JSON)\n\n(failed: {e})\n\n")

    successful = sum(1 for v in json_results.values() if v is not None)
    if successful == 0:
        _log(log_path, "\n**RESULT: ALL MEMBERS FAILED**\n")
        _archive_council_log(log_path)
        raise RuntimeError("all council members failed to produce JSON proposals")

    ts_end = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    _log(log_path, f"---\n\nFinished: {ts_end}\n")

    _archive_council_log(log_path)
    return json_results, log_path


def planner_model() -> str | None:
    return os.getenv("AGENT_MODEL") or None
