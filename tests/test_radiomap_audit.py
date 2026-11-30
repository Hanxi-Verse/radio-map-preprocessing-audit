import sys
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "access_diagnostics"))

import radiomap_audit as audit  # noqa: E402


class _SyntheticRadioDataset:
    """Tiny in-memory synthetic dataset exercising Check 1-3 without RadioMapSeer."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.map_ids = [0, 1]
        self.num_tx = 80
        self.h = 256
        self.w = 256
        self.ys, self.xs = np.meshgrid(
            np.arange(self.h, dtype=np.float32),
            np.arange(self.w, dtype=np.float32),
            indexing="ij",
        )

    def __len__(self) -> int:
        return len(self.map_ids) * self.num_tx

    def __getitem__(self, idx: int):
        tx_id = idx % self.num_tx
        r_tx, c_tx = (40, 50) if tx_id == 0 else (180, 190)

        b = np.zeros((self.h, self.w), dtype=np.float32)
        b[100:140, 100:140] = 255.0 if "byte" in self.mode else 1.0

        t = np.zeros((self.h, self.w), dtype=np.float32)
        t[r_tx, c_tx] = 255.0 if "byte" in self.mode else 1.0

        if "buggy" in self.mode:
            d = np.sqrt(self.ys**2 + self.xs**2) / 362.0
        elif "zero" in self.mode:
            d = np.zeros((self.h, self.w), dtype=np.float32)
        else:
            d = np.sqrt((self.ys - r_tx) ** 2 + (self.xs - c_tx) ** 2) / 362.0

        x = torch.from_numpy(np.stack([b, t, d], axis=0))
        y = torch.full((1, self.h, self.w), 0.5, dtype=torch.float32)
        return x, y, 0, tx_id, "synthetic"


class RadioMapAuditTests(unittest.TestCase):
    def test_valid_unit_correct_passes_checks_1_to_3(self) -> None:
        ds = _SyntheticRadioDataset("unit_correct")
        res = audit.audit_dataset_geometry_and_scale(ds, has_distance_channel=True, n_pairs=2)
        self.assertEqual(res["check1_geometry"]["status"], "PASS")
        self.assertEqual(res["check2_scale"]["status"], "PASS")
        self.assertEqual(res["check3_target"]["status"], "PASS")

    def test_buggy_tx_independent_distance_fails_check_1(self) -> None:
        ds = _SyntheticRadioDataset("unit_buggy")
        res = audit.audit_dataset_geometry_and_scale(ds, has_distance_channel=True, n_pairs=2)
        self.assertIn("FAIL (TX_INDEPENDENT)", res["check1_geometry"]["status"])

    def test_byte_scale_disparity_fails_check_2(self) -> None:
        ds = _SyntheticRadioDataset("byte_correct")
        res = audit.audit_dataset_geometry_and_scale(ds, has_distance_channel=True, n_pairs=2)
        self.assertIn("FAIL (SCALE_DISPARITY)", res["check2_scale"]["status"])

    def test_spatial_grounding_check_4(self) -> None:
        shallow_enc = [
            ("c1a", 3, 1), ("c1b", 3, 1), ("p1", 2, 2),
            ("c2a", 3, 1), ("c2b", 3, 1), ("p2", 2, 2),
            ("c3a", 3, 1), ("c3b", 3, 1), ("p3", 2, 2),
            ("c4a", 3, 1), ("c4b", 3, 1), ("p4", 2, 2),
        ]
        fail_res = audit.audit_spatial_grounding(
            "Hybrid_NoPE_Zero", shallow_enc,
            has_global_attention=True, has_positional_encoding=False, has_explicit_coord_or_dist=False,
        )
        self.assertEqual(fail_res["status"], "FAIL (UNGROUNDED_ATTENTION)")
        pass_res = audit.audit_spatial_grounding(
            "Hybrid_2DPE_Zero", shallow_enc,
            has_global_attention=True, has_positional_encoding=True, has_explicit_coord_or_dist=False,
        )
        self.assertEqual(pass_res["status"], "PASS (PE_GROUNDED)")


if __name__ == "__main__":
    unittest.main()
