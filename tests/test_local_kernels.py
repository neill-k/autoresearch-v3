from __future__ import annotations

import unittest

import torch

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "speedrun"))

import local_kernels


class LocalKernelTests(unittest.TestCase):
    def test_resolve_local_kernel_mode_defaults_to_triton(self) -> None:
        self.assertEqual(local_kernels.resolve_local_kernel_mode(""), local_kernels.DEFAULT_KERNEL_MODE)

    def test_resolve_local_kernel_mode_accepts_eager_alias(self) -> None:
        self.assertEqual(local_kernels.resolve_local_kernel_mode("torch"), local_kernels.EAGER_KERNEL_MODE)

    def test_matrix_fallbacks_write_into_out_tensor(self) -> None:
        A = torch.randn(4, 3)
        out = torch.empty(4, 4)
        returned = local_kernels.xxt(A, out=out)
        self.assertIs(returned, out)
        self.assertTrue(torch.allclose(out, A @ A.transpose(-2, -1)))

    def test_softcapped_cross_entropy_returns_per_row_losses(self) -> None:
        x = torch.randn(5, 4)
        weight = torch.randn(4, 7)
        targets = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
        mtp_weights = torch.tensor([1.0, 0.5], dtype=torch.float32)

        losses = local_kernels.softcapped_cross_entropy(
            x,
            targets,
            mtp_weights,
            weight,
            1.0,
            1.0,
            1.0,
        )

        self.assertEqual(losses.shape, (5,))
        self.assertTrue(torch.isfinite(losses).all())

    def test_relu_squared_mlp_matches_projection_shapes(self) -> None:
        x = torch.randn(2, 3, 4)
        w1 = torch.randn(6, 4)
        w2 = torch.randn(6, 4)

        output = local_kernels.relu_squared_mlp(x, w1, w2)

        self.assertEqual(output.shape, x.shape)


if __name__ == "__main__":
    unittest.main()
