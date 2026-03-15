from __future__ import annotations

import unittest

import torch

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "speedrun"))

import local_attention


class LocalAttentionTests(unittest.TestCase):
    def test_resolve_local_attn_backend_defaults_to_flash_attention(self) -> None:
        self.assertEqual(local_attention.resolve_local_attn_backend(""), local_attention.DEFAULT_BACKEND)

    def test_resolve_local_attn_backend_accepts_sdpa_alias(self) -> None:
        self.assertEqual(local_attention.resolve_local_attn_backend("sdpa"), local_attention.SDPA_BACKEND)

    def test_resolve_local_compile_mode_maps_disabled_to_eager(self) -> None:
        self.assertEqual(local_attention.resolve_local_compile_mode("disabled"), local_attention.EAGER_COMPILE_MODE)

    def test_packed_sdpa_varlen_attention_preserves_shape(self) -> None:
        q = torch.randn(1, 8, 2, 4, dtype=torch.float32)
        k = torch.randn(1, 8, 2, 4, dtype=torch.float32)
        v = torch.randn(1, 8, 2, 4, dtype=torch.float32)
        seqlens = torch.tensor([0, 3, 8], dtype=torch.int32)

        output = local_attention.packed_sdpa_varlen_attention(
            q,
            k,
            v,
            seqlens=seqlens,
            softmax_scale=0.5,
            left_window=2,
        )

        self.assertEqual(output.shape, q.shape)
        self.assertEqual(output.dtype, q.dtype)


if __name__ == "__main__":
    unittest.main()
