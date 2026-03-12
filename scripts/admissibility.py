from __future__ import annotations

import argparse
import ast
import json
import subprocess
from pathlib import Path

from db import ROOT

FORBIDDEN_PATH_PREFIXES = (
    "speedrun/data/",
)
FORBIDDEN_PATH_FRAGMENTS = (
    "tokenizer",
    "tiktoken",
)


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def is_tree_spec(spec: str) -> bool:
    return Path(spec).exists()


def tree_root(spec: str) -> Path:
    root = Path(spec).resolve()
    if (root / "speedrun").exists():
        return root
    if root.name == "speedrun" and root.is_dir():
        return root.parent
    raise FileNotFoundError(f"tree spec does not contain speedrun/: {spec}")


def tree_file_text(spec: str, path: str) -> str:
    return (tree_root(spec) / path).read_text()


def tree_changed_files(baseline_spec: str, candidate_spec: str) -> list[str]:
    baseline_root = tree_root(baseline_spec) / "speedrun"
    candidate_root = tree_root(candidate_spec) / "speedrun"
    baseline_files = {
        str(path.relative_to(baseline_root)).replace("\\", "/"): path
        for path in baseline_root.rglob("*")
        if path.is_file()
    }
    candidate_files = {
        str(path.relative_to(candidate_root)).replace("\\", "/"): path
        for path in candidate_root.rglob("*")
        if path.is_file()
    }
    changed: list[str] = []
    for relpath in sorted(set(baseline_files) | set(candidate_files)):
        baseline_path = baseline_files.get(relpath)
        candidate_path = candidate_files.get(relpath)
        if baseline_path is None or candidate_path is None:
            changed.append(f"speedrun/{relpath}")
            continue
        if baseline_path.read_bytes() != candidate_path.read_bytes():
            changed.append(f"speedrun/{relpath}")
    return changed


def changed_files(baseline_ref: str, candidate_ref: str) -> list[str]:
    if is_tree_spec(baseline_ref) and is_tree_spec(candidate_ref):
        return tree_changed_files(baseline_ref, candidate_ref)
    output = git_output("diff", "--name-only", baseline_ref, candidate_ref, "--", "speedrun")
    return [line for line in output.splitlines() if line]


def diff_text(baseline_ref: str, candidate_ref: str) -> str:
    if is_tree_spec(baseline_ref) and is_tree_spec(candidate_ref):
        completed = subprocess.run(
            [
                "git",
                "diff",
                "--no-index",
                "--unified=0",
                str(tree_root(baseline_ref) / "speedrun"),
                str(tree_root(candidate_ref) / "speedrun"),
            ],
            cwd=ROOT,
            check=False,
            text=True,
            capture_output=True,
        )
        if completed.returncode not in (0, 1):
            raise RuntimeError(completed.stderr.strip() or "git diff --no-index failed")
        return completed.stdout
    return git_output("diff", "--unified=0", baseline_ref, candidate_ref, "--", "speedrun")


def show_file(ref: str, path: str) -> str:
    if is_tree_spec(ref):
        return tree_file_text(ref, path)
    return git_output("show", f"{ref}:{path}")


def compile_signatures(source: str) -> list[str]:
    tree = ast.parse(source)
    signatures: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if func.value.id == "torch" and func.attr == "compile":
                signatures.append(
                    json.dumps(
                        {
                            "args": [ast.dump(arg, include_attributes=False) for arg in node.args],
                            "keywords": {
                                kw.arg: ast.dump(kw.value, include_attributes=False)
                                for kw in node.keywords
                                if kw.arg is not None
                            },
                        },
                        sort_keys=True,
                    )
                )
    return sorted(signatures)


def evaluate(baseline_ref: str, candidate_ref: str, candidate_class: str) -> dict[str, object]:
    changed = changed_files(baseline_ref, candidate_ref)
    diff = diff_text(baseline_ref, candidate_ref)
    violations: list[str] = []

    if any(path.startswith(FORBIDDEN_PATH_PREFIXES) for path in changed):
        violations.append("Explicit changes under speedrun/data/ are not admissible for speedrun candidates.")
    if any(fragment in path for fragment in FORBIDDEN_PATH_FRAGMENTS for path in changed):
        violations.append("Tokenizer-related files are not admissible for speedrun candidates.")

    added_lines = [line for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")]
    if any("torch._inductor.config" in line for line in added_lines):
        violations.append("Added torch._inductor.config changes are forbidden by speedrun admissibility rules.")

    baseline_compile = compile_signatures(show_file(baseline_ref, "speedrun/train_gpt.py"))
    candidate_compile = compile_signatures(show_file(candidate_ref, "speedrun/train_gpt.py"))
    if baseline_compile != candidate_compile:
        violations.append("torch.compile call signatures changed between baseline and candidate.")

    return {
        "baseline_ref": baseline_ref,
        "candidate_class": candidate_class,
        "candidate_ref": candidate_ref,
        "changed_files": changed,
        "status": "pass" if not violations else "fail",
        "violations": violations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--candidate-ref", required=True)
    parser.add_argument("--candidate-class", default="hybrid", choices=("ml", "systems", "hybrid"))
    args = parser.parse_args()

    summary = evaluate(args.baseline_ref, args.candidate_ref, args.candidate_class)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
