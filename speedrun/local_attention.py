from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel


DEFAULT_BACKEND = "flash_attention_3"
SDPA_BACKEND = "sdpa"
EAGER_COMPILE_MODE = "eager"
DEFAULT_COMPILE_MODE = "default"


def resolve_local_attn_backend(value: str | None = None) -> str:
    backend = (value if value is not None else os.environ.get("OPTISEARCH_LOCAL_ATTN_BACKEND", "")).strip().lower()
    if not backend:
        return DEFAULT_BACKEND
    aliases = {
        "flash": DEFAULT_BACKEND,
        "flash_attention_3": DEFAULT_BACKEND,
        "flash-attention-3": DEFAULT_BACKEND,
        "sdpa": SDPA_BACKEND,
    }
    resolved = aliases.get(backend)
    if resolved is None:
        raise ValueError(f"unsupported local attention backend: {backend}")
    return resolved


def resolve_local_compile_mode(value: str | None = None) -> str:
    mode = (value if value is not None else os.environ.get("OPTISEARCH_LOCAL_COMPILE_MODE", "")).strip().lower()
    if not mode:
        return DEFAULT_COMPILE_MODE
    aliases = {
        "default": DEFAULT_COMPILE_MODE,
        "compile": DEFAULT_COMPILE_MODE,
        "eager": EAGER_COMPILE_MODE,
        "off": EAGER_COMPILE_MODE,
        "disabled": EAGER_COMPILE_MODE,
    }
    resolved = aliases.get(mode)
    if resolved is None:
        raise ValueError(f"unsupported local compile mode: {mode}")
    return resolved


def _causal_window_mask(length: int, *, device: torch.device, left_window: int) -> Tensor:
    q_positions = torch.arange(length, device=device)
    k_positions = torch.arange(length, device=device)
    mask = k_positions.unsqueeze(0) <= q_positions.unsqueeze(1)
    if left_window > 0:
        mask = mask & (k_positions.unsqueeze(0) >= (q_positions.unsqueeze(1) - left_window))
    return mask.view(1, 1, length, length)


def packed_sdpa_varlen_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    seqlens: Tensor,
    softmax_scale: float,
    left_window: int,
) -> Tensor:
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k, and v must have shape [B, T, H, D]")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must share the same shape")
    if q.size(0) != 1:
        raise ValueError("packed SDPA fallback only supports batch size 1")

    boundaries = [int(offset) for offset in seqlens.detach().cpu().tolist()]
    if len(boundaries) < 2:
        raise ValueError("seqlens must contain at least two cumulative offsets")

    outputs: list[Tensor] = []
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]):
        for start, end in zip(boundaries, boundaries[1:]):
            if end <= start:
                continue
            q_seq = q[:, start:end].transpose(1, 2)
            k_seq = k[:, start:end].transpose(1, 2)
            v_seq = v[:, start:end].transpose(1, 2)
            mask = _causal_window_mask(end - start, device=q.device, left_window=left_window)
            seq_out = F.scaled_dot_product_attention(
                q_seq,
                k_seq,
                v_seq,
                attn_mask=mask,
                dropout_p=0.0,
                is_causal=False,
                scale=softmax_scale,
            )
            outputs.append(seq_out.transpose(1, 2))
    if not outputs:
        return torch.empty_like(q)
    return torch.cat(outputs, dim=1)
