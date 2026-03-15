from __future__ import annotations

import json
from pathlib import Path

REQUIRED_METRICS_KEYS = (
    "candidate_commit",
    "events",
    "last_step",
    "peak_mem_mb",
    "proxy_lane",
    "status",
    "upstream_commit",
)


def load_metrics(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def final_validation_event(metrics: dict) -> dict | None:
    for event in reversed(metrics.get("events", [])):
        if event.get("event") == "validation":
            return event
    return None


def summarize_metrics(metrics: dict) -> dict[str, object]:
    validation = final_validation_event(metrics)
    return {
        "candidate_commit": metrics.get("candidate_commit"),
        "completed_step": metrics.get("completed_step", metrics.get("last_step")),
        "last_step": metrics.get("last_step"),
        "local_attn_backend": metrics.get("local_attn_backend"),
        "local_compile_mode": metrics.get("local_compile_mode"),
        "local_kernel_mode": metrics.get("local_kernel_mode"),
        "last_train_time_ms": metrics.get("last_train_time_ms"),
        "last_val_loss": validation.get("val_loss") if validation else metrics.get("last_val_loss"),
        "peak_mem_mb": metrics.get("peak_mem_mb"),
        "proxy_lane": metrics.get("proxy_lane"),
        "status": metrics.get("status"),
        "stop_reason": metrics.get("stop_reason"),
        "upstream_commit": metrics.get("upstream_commit"),
        "validation_checkpoint_count": metrics.get("checkpoint_count", 0),
    }


def summarize_metrics_file(path: str | Path) -> dict[str, object]:
    return summarize_metrics(load_metrics(path))


def metrics_contract_errors(
    metrics: dict,
    *,
    expected_lane: str | None = None,
    expected_candidate_commit: str | None = None,
    expected_upstream_commit: str | None = None,
) -> list[str]:
    errors: list[str] = []
    for key in REQUIRED_METRICS_KEYS:
        if key not in metrics:
            errors.append(f"missing metrics key: {key}")
    events = metrics.get("events")
    if not isinstance(events, list):
        errors.append("metrics.events must be a list")
        events = []
    validation_events = [event for event in events if isinstance(event, dict) and event.get("event") == "validation"]
    validation = validation_events[-1] if validation_events else None
    if metrics.get("status") in {"completed", "stopped_early"} and validation is None:
        errors.append("completed metrics missing validation event")
    event_steps = [event.get("step") for event in events if isinstance(event, dict) and event.get("step") is not None]
    if any(not isinstance(step, int) for step in event_steps):
        errors.append("metrics events contain non-integer step values")
    if event_steps != sorted(event_steps):
        errors.append("metrics event steps are not monotonic")
    checkpoint_indexes = [event.get("checkpoint_index") for event in validation_events if event.get("checkpoint_index") is not None]
    if any(not isinstance(index, int) for index in checkpoint_indexes):
        errors.append("validation events contain non-integer checkpoint_index values")
    if checkpoint_indexes != sorted(checkpoint_indexes):
        errors.append("validation checkpoint indexes are not monotonic")
    checkpoint_count = metrics.get("checkpoint_count")
    if checkpoint_count is not None and checkpoint_count != len(validation_events):
        errors.append(
            f"checkpoint_count mismatch: expected {len(validation_events)} from events, got {checkpoint_count}"
        )
    if event_steps:
        last_step = metrics.get("last_step")
        if last_step != max(event_steps):
            errors.append(f"last_step mismatch: expected {max(event_steps)}, got {last_step}")
    if validation is not None:
        if metrics.get("last_val_loss") is not None and metrics.get("last_val_loss") != validation.get("val_loss"):
            errors.append(
                "last_val_loss mismatch: "
                f"expected {validation.get('val_loss')} from final validation event, got {metrics.get('last_val_loss')}"
            )
        if metrics.get("last_train_time_ms") is not None and metrics.get("last_train_time_ms") != validation.get("train_time_ms"):
            errors.append(
                "last_train_time_ms mismatch: "
                f"expected {validation.get('train_time_ms')} from final validation event, got {metrics.get('last_train_time_ms')}"
            )
    if expected_lane is not None and metrics.get("proxy_lane") != expected_lane:
        errors.append(f"proxy_lane mismatch: expected {expected_lane}, got {metrics.get('proxy_lane')}")
    if expected_candidate_commit is not None and metrics.get("candidate_commit") != expected_candidate_commit:
        errors.append(
            "candidate_commit mismatch: "
            f"expected {expected_candidate_commit}, got {metrics.get('candidate_commit')}"
        )
    if expected_upstream_commit is not None and metrics.get("upstream_commit") != expected_upstream_commit:
        errors.append(
            "upstream_commit mismatch: "
            f"expected {expected_upstream_commit}, got {metrics.get('upstream_commit')}"
        )
    return errors


def inspect_metrics_file(
    path: str | Path,
    *,
    expected_lane: str | None = None,
    expected_candidate_commit: str | None = None,
    expected_upstream_commit: str | None = None,
) -> tuple[dict[str, object], dict, list[str]]:
    metrics = load_metrics(path)
    summary = summarize_metrics(metrics)
    errors = metrics_contract_errors(
        metrics,
        expected_lane=expected_lane,
        expected_candidate_commit=expected_candidate_commit,
        expected_upstream_commit=expected_upstream_commit,
    )
    if errors:
        summary = {
            **summary,
            "metrics_errors": errors,
            "status": "invalid_metrics_contract",
        }
    return summary, metrics, errors


def metrics_are_successful(summary: dict[str, object]) -> bool:
    return summary.get("status") in {"completed", "stopped_early"} and summary.get("last_val_loss") is not None
