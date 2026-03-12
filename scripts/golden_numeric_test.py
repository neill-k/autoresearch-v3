from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch

from db import ROOT


@contextmanager
def temporary_worktree(ref: str):
    tempdir = tempfile.mkdtemp(prefix="autoresearch-numeric-")
    try:
        subprocess.run(["git", "worktree", "add", "--detach", tempdir, ref], cwd=ROOT, check=True)
        yield Path(tempdir)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", tempdir], cwd=ROOT, check=False)


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def case_xxt(module):
    x = torch.randn(2, 64, 48, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(2, 64, 64, device="cuda", dtype=torch.bfloat16)
    module.XXT(x, out=out)
    torch.cuda.synchronize()
    return out.float()


def case_xtx(module):
    x = torch.randn(2, 64, 48, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(2, 48, 48, device="cuda", dtype=torch.bfloat16)
    module.XTX(x, out=out)
    torch.cuda.synchronize()
    return out.float()


def case_ba_plus_caa(module):
    a = torch.randn(2, 48, 48, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(a)
    module.ba_plus_cAA(a, alpha=0.125, beta=-0.5, out=out)
    torch.cuda.synchronize()
    return out.float()


def case_transpose_copy(module):
    src = torch.randn(96, 64, device="cuda", dtype=torch.bfloat16)
    dst = torch.empty(64, 96, device="cuda", dtype=torch.bfloat16)
    module.transpose_copy(src, dst)
    torch.cuda.synchronize()
    return dst.float()


def case_transpose_add(module):
    src = torch.randn(96, 64, device="cuda", dtype=torch.bfloat16)
    dst = torch.randn(64, 96, device="cuda", dtype=torch.bfloat16)
    module.transpose_add(src, dst)
    torch.cuda.synchronize()
    return dst.float()


CASES = {
    "XXT": case_xxt,
    "XTX": case_xtx,
    "ba_plus_cAA": case_ba_plus_caa,
    "transpose_add": case_transpose_add,
    "transpose_copy": case_transpose_copy,
}


def compare_modules(baseline_ref: str, candidate_ref: str) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("golden_numeric_test.py requires CUDA")

    results: list[dict[str, object]] = []
    with temporary_worktree(baseline_ref) as baseline_tree, temporary_worktree(candidate_ref) as candidate_tree:
        baseline_module = load_module("baseline_triton_kernels", baseline_tree / "speedrun" / "triton_kernels.py")
        candidate_module = load_module("candidate_triton_kernels", candidate_tree / "speedrun" / "triton_kernels.py")

        for name, case in CASES.items():
            torch.manual_seed(0)
            baseline_output = case(baseline_module)
            torch.manual_seed(0)
            candidate_output = case(candidate_module)
            max_abs_diff = float((baseline_output - candidate_output).abs().max().item())
            torch.testing.assert_close(candidate_output, baseline_output, rtol=1e-3, atol=1e-2)
            results.append({"case": name, "max_abs_diff": max_abs_diff})

    return {
        "baseline_ref": baseline_ref,
        "candidate_ref": candidate_ref,
        "cases": results,
        "status": "pass",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--candidate-ref", required=True)
    args = parser.parse_args()

    summary = compare_modules(args.baseline_ref, args.candidate_ref)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
