from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor


DEFAULT_KERNEL_MODE = "triton"
EAGER_KERNEL_MODE = "eager"


def resolve_local_kernel_mode(value: str | None = None) -> str:
    mode = (value if value is not None else os.environ.get("OPTISEARCH_LOCAL_KERNEL_MODE", "")).strip().lower()
    if not mode:
        return DEFAULT_KERNEL_MODE
    aliases = {
        "triton": DEFAULT_KERNEL_MODE,
        "default": DEFAULT_KERNEL_MODE,
        "eager": EAGER_KERNEL_MODE,
        "torch": EAGER_KERNEL_MODE,
        "fallback": EAGER_KERNEL_MODE,
    }
    resolved = aliases.get(mode)
    if resolved is None:
        raise ValueError(f"unsupported local kernel mode: {mode}")
    return resolved


def xxt(A: Tensor, *, out: Tensor) -> Tensor:
    result = A @ A.transpose(-2, -1)
    out.copy_(result)
    return out


def xtx(A: Tensor, *, out: Tensor) -> Tensor:
    result = A.transpose(-2, -1) @ A
    out.copy_(result)
    return out


def ba_plus_caa(A: Tensor, *, alpha: float, beta: float, out: Tensor) -> Tensor:
    result = beta * A + alpha * (A @ A)
    out.copy_(result)
    return out


def transpose_copy(src: Tensor, dst: Tensor) -> Tensor:
    dst.copy_(src.transpose(-2, -1).contiguous())
    return dst


def transpose_add(src: Tensor, dst: Tensor) -> Tensor:
    dst.add_(src.transpose(-2, -1))
    return dst


def relu_squared_mlp(x: Tensor, W1: Tensor, W2: Tensor) -> Tensor:
    hidden = F.linear(x, W1.type_as(x))
    hidden = F.relu(hidden).square()
    return hidden @ W2.type_as(hidden)


def softcapped_cross_entropy(
    x: Tensor,
    targets: Tensor,
    mtp_weights: Tensor | None,
    lm_head_weight: Tensor,
    x_s: float,
    w_s: float,
    grad_s: float,
    A: float = 23.0,
    B: float = 5.0,
    C: float = 7.5,
) -> Tensor:
    del x_s, w_s, grad_s
    logits = (x @ lm_head_weight.type_as(x)).float()
    logits = A * torch.sigmoid((logits + B) / C)
    log_probs = torch.log_softmax(logits, dim=-1)
    if mtp_weights is None:
        mtp_weights = torch.tensor([1.0], device=x.device, dtype=torch.float32)
    else:
        mtp_weights = mtp_weights.to(device=x.device, dtype=torch.float32)

    n_rows = log_probs.size(0)
    losses = torch.zeros(n_rows, device=x.device, dtype=torch.float32)
    row_indexes = torch.arange(n_rows, device=x.device)
    for offset, weight in enumerate(mtp_weights):
        active_rows = n_rows - offset
        if active_rows <= 0:
            break
        if float(weight.item()) == 0.0:
            continue
        shifted_targets = targets[offset:offset + active_rows]
        valid = (shifted_targets >= 0) & (shifted_targets < log_probs.size(-1))
        if not torch.any(valid):
            continue
        penalty = torch.zeros(active_rows, device=x.device, dtype=torch.float32)
        penalty[valid] = -log_probs[row_indexes[:active_rows][valid], shifted_targets[valid].long()]
        losses[:active_rows] += weight * penalty
    return losses
