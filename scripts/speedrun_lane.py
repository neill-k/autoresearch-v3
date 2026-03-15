from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from db import ROOT

try:
    import yaml
except ImportError as exc:  # pragma: no cover - import guard for operators
    raise SystemExit("PyYAML is required for speedrun lane configs. Run `uv sync` to install it.") from exc


LANES_DIR = ROOT / "lanes"
TRAIN_SCRIPT = "speedrun/train_gpt.py"
ENV_KEY_MAP = {
    "early_stop_after_checkpoint": "OPTISEARCH_EARLY_STOP_AFTER_CHECKPOINT",
    "local_attn_backend": "OPTISEARCH_LOCAL_ATTN_BACKEND",
    "local_compile_mode": "OPTISEARCH_LOCAL_COMPILE_MODE",
    "local_kernel_mode": "OPTISEARCH_LOCAL_KERNEL_MODE",
    "num_extension_iterations": "OPTISEARCH_NUM_EXTENSION_ITERATIONS",
    "num_scheduled_iterations": "OPTISEARCH_NUM_SCHEDULED_ITERATIONS",
    "stage_batch_multipliers": "OPTISEARCH_STAGE_BATCH_MULTIPLIERS",
    "stage_seq_len_multipliers": "OPTISEARCH_STAGE_SEQ_LEN_MULTIPLIERS",
    "stream_dump_batches": "OPTISEARCH_STREAM_DUMP_BATCHES",
    "stream_dump_path": "OPTISEARCH_STREAM_DUMP_PATH",
    "stream_dump_preview_tokens": "OPTISEARCH_STREAM_DUMP_PREVIEW_TOKENS",
    "stream_dump_splits": "OPTISEARCH_STREAM_DUMP_SPLITS",
    "val_batch_size": "OPTISEARCH_VAL_BATCH_SIZE",
    "val_loss_every": "OPTISEARCH_VAL_LOSS_EVERY",
    "val_tokens": "OPTISEARCH_VAL_TOKENS",
}
CUDA12_RUNTIME_PATH_CANDIDATES = (
    Path("/usr/local/lib/ollama/cuda_v12"),
    Path("/usr/local/cuda-12.8/targets/sbsa-linux/lib"),
    Path("/usr/local/cuda/compat"),
)
PTXAS_PATH_CANDIDATES = (
    Path("/usr/local/cuda/bin/ptxas"),
    Path("/usr/local/cuda-13.0/bin/ptxas"),
    Path("/usr/local/cuda-13/bin/ptxas"),
)


def resolve_lane_path(lane: str | Path) -> Path:
    lane_path = Path(lane)
    if lane_path.is_absolute() and lane_path.exists():
        return lane_path
    if lane_path.exists():
        return lane_path.resolve()
    candidate = LANES_DIR / lane_path
    if candidate.suffix:
        if candidate.exists():
            return candidate.resolve()
    else:
        yaml_candidate = candidate.with_suffix(".yaml")
        if yaml_candidate.exists():
            return yaml_candidate.resolve()
    raise FileNotFoundError(f"unknown lane config: {lane}")


def load_lane(lane: str | Path) -> dict[str, Any]:
    path = resolve_lane_path(lane)
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"lane file must be a mapping: {path}")
    payload.setdefault("name", path.stem)
    payload.setdefault("launcher", {})
    payload.setdefault("overrides", {})
    payload["_path"] = str(path)
    return payload


def _encode_env_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    return str(value)


def _prepend_env_path(existing: str | None, prefix: str) -> str:
    parts = [prefix]
    if existing:
        parts.extend(segment for segment in existing.split(":") if segment)
    ordered: list[str] = []
    seen: set[str] = set()
    for segment in parts:
        if segment in seen:
            continue
        seen.add(segment)
        ordered.append(segment)
    return ":".join(ordered)


def runtime_env_overrides() -> dict[str, str]:
    env = {
        "DATA_PATH": str(ROOT / "speedrun"),
        "HF_HUB_DISABLE_XET": "1",
    }
    for candidate in PTXAS_PATH_CANDIDATES:
        if candidate.exists():
            env["TRITON_PTXAS_PATH"] = str(candidate)
            break
    for candidate in CUDA12_RUNTIME_PATH_CANDIDATES:
        if (candidate / "libcudart.so.12").exists():
            env["LD_LIBRARY_PATH"] = _prepend_env_path(os.environ.get("LD_LIBRARY_PATH"), str(candidate))
            break
    return env


def lane_overrides_to_env(
    lane: dict[str, Any],
    *,
    candidate_commit: str | None = None,
    upstream_commit: str | None = None,
    seed: int | None = None,
    metrics_path: str | None = None,
    stream_dump_path: str | None = None,
) -> dict[str, str]:
    env: dict[str, str] = {
        **runtime_env_overrides(),
        "OPTISEARCH_PROXY_LANE": str(lane["name"]),
    }
    if candidate_commit:
        env["OPTISEARCH_CANDIDATE_COMMIT"] = candidate_commit
    if upstream_commit:
        env["OPTISEARCH_UPSTREAM_COMMIT"] = upstream_commit
    if seed is not None:
        env["OPTISEARCH_SEED"] = str(seed)
    if metrics_path:
        env["OPTISEARCH_METRICS_PATH"] = metrics_path
    if stream_dump_path:
        env["OPTISEARCH_STREAM_DUMP_PATH"] = stream_dump_path

    for key, value in lane.get("overrides", {}).items():
        if value is None:
            continue
        env_key = ENV_KEY_MAP.get(key)
        if env_key is None:
            continue
        env[env_key] = _encode_env_value(value)
    return env


def build_torchrun_command(lane: dict[str, Any]) -> list[str]:
    launcher = lane.get("launcher", {})
    nproc_per_node = int(launcher.get("nproc_per_node", 1))
    torchrun_args = list(launcher.get("torchrun_args", ["--standalone"]))
    script = str(launcher.get("script", TRAIN_SCRIPT))
    return ["torchrun", *torchrun_args, f"--nproc_per_node={nproc_per_node}", script]


def lane_runtime_payload(lane: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return {
        "command": build_torchrun_command(lane),
        "cwd": str(ROOT),
        "env": {**os.environ, **lane_overrides_to_env(lane, **kwargs)},
        "lane": lane,
    }
