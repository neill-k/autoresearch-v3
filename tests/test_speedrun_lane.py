from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import speedrun_lane


class SpeedrunLaneEnvTests(unittest.TestCase):
    def test_runtime_env_overrides_adds_cuda12_compat_and_disables_xet(self) -> None:
        tempdir = tempfile.TemporaryDirectory(prefix="speedrun-lane-env-")
        compat_dir = Path(tempdir.name)
        (compat_dir / "libcudart.so.12").write_text("")
        original_candidates = speedrun_lane.CUDA12_RUNTIME_PATH_CANDIDATES
        original_ptxas = speedrun_lane.PTXAS_PATH_CANDIDATES
        original_ld = os.environ.get("LD_LIBRARY_PATH")
        try:
            speedrun_lane.CUDA12_RUNTIME_PATH_CANDIDATES = (compat_dir,)
            speedrun_lane.PTXAS_PATH_CANDIDATES = ()
            os.environ["LD_LIBRARY_PATH"] = "/existing/lib"
            env = speedrun_lane.lane_overrides_to_env({"name": "gb10_smoke", "overrides": {}})
        finally:
            speedrun_lane.CUDA12_RUNTIME_PATH_CANDIDATES = original_candidates
            speedrun_lane.PTXAS_PATH_CANDIDATES = original_ptxas
            if original_ld is None:
                os.environ.pop("LD_LIBRARY_PATH", None)
            else:
                os.environ["LD_LIBRARY_PATH"] = original_ld
            tempdir.cleanup()

        self.assertEqual(env["HF_HUB_DISABLE_XET"], "1")
        self.assertEqual(env["DATA_PATH"], str(ROOT / "speedrun"))
        self.assertEqual(env["LD_LIBRARY_PATH"], f"{compat_dir}:/existing/lib")

    def test_runtime_env_overrides_deduplicates_existing_library_path(self) -> None:
        tempdir = tempfile.TemporaryDirectory(prefix="speedrun-lane-env-")
        compat_dir = Path(tempdir.name)
        (compat_dir / "libcudart.so.12").write_text("")
        original_candidates = speedrun_lane.CUDA12_RUNTIME_PATH_CANDIDATES
        original_ptxas = speedrun_lane.PTXAS_PATH_CANDIDATES
        original_ld = os.environ.get("LD_LIBRARY_PATH")
        try:
            speedrun_lane.CUDA12_RUNTIME_PATH_CANDIDATES = (compat_dir,)
            speedrun_lane.PTXAS_PATH_CANDIDATES = ()
            os.environ["LD_LIBRARY_PATH"] = f"{compat_dir}:/existing/lib"
            env = speedrun_lane.runtime_env_overrides()
        finally:
            speedrun_lane.CUDA12_RUNTIME_PATH_CANDIDATES = original_candidates
            speedrun_lane.PTXAS_PATH_CANDIDATES = original_ptxas
            if original_ld is None:
                os.environ.pop("LD_LIBRARY_PATH", None)
            else:
                os.environ["LD_LIBRARY_PATH"] = original_ld
            tempdir.cleanup()

        self.assertEqual(env["LD_LIBRARY_PATH"], f"{compat_dir}:/existing/lib")

    def test_runtime_env_overrides_sets_triton_ptxas_path(self) -> None:
        tempdir = tempfile.TemporaryDirectory(prefix="speedrun-lane-ptxas-")
        ptxas_dir = Path(tempdir.name)
        ptxas_path = ptxas_dir / "ptxas"
        ptxas_path.write_text("")
        original_ptxas = speedrun_lane.PTXAS_PATH_CANDIDATES
        try:
            speedrun_lane.PTXAS_PATH_CANDIDATES = (ptxas_path,)
            env = speedrun_lane.runtime_env_overrides()
        finally:
            speedrun_lane.PTXAS_PATH_CANDIDATES = original_ptxas
            tempdir.cleanup()

        self.assertEqual(env["TRITON_PTXAS_PATH"], str(ptxas_path))

    def test_lane_overrides_include_local_attention_and_compile_mode(self) -> None:
        env = speedrun_lane.lane_overrides_to_env(
            {
                "name": "gb10_smoke",
                "overrides": {
                    "local_attn_backend": "sdpa",
                    "local_compile_mode": "eager",
                    "local_kernel_mode": "eager",
                    "val_batch_size": 8192,
                },
            }
        )

        self.assertEqual(env["OPTISEARCH_LOCAL_ATTN_BACKEND"], "sdpa")
        self.assertEqual(env["OPTISEARCH_LOCAL_COMPILE_MODE"], "eager")
        self.assertEqual(env["OPTISEARCH_LOCAL_KERNEL_MODE"], "eager")
        self.assertEqual(env["OPTISEARCH_VAL_BATCH_SIZE"], "8192")


if __name__ == "__main__":
    unittest.main()
