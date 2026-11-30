import unittest

import numpy as np
from scipy.ndimage import distance_transform_edt

from paper_experiments.common import (
    DISTANCE_SCALE,
    IMAGE_SIZE,
    PREPROCESS_SPECS,
    ControlledRadioMapDataset,
    split_map_ids,
)


def distance_only_dataset(preprocess: str) -> ControlledRadioMapDataset:
    dataset = ControlledRadioMapDataset.__new__(ControlledRadioMapDataset)
    dataset.spec = PREPROCESS_SPECS[preprocess]
    dataset._buggy_distance = (
        distance_transform_edt(np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8))
        / DISTANCE_SCALE
    ).astype(np.float32)
    return dataset


class PreprocessingAuditTests(unittest.TestCase):
    def test_legacy_split_is_complete_and_disjoint(self) -> None:
        train = split_map_ids("legacy", "train")
        val = split_map_ids("legacy", "val")
        test = split_map_ids("legacy", "test")

        self.assertEqual((len(train), len(val), len(test)), (501, 100, 99))
        self.assertEqual(len(set(train) | set(val) | set(test)), 700)
        self.assertFalse(set(train) & set(val))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(val) & set(test))

    def test_buggy_distance_is_transmitter_independent(self) -> None:
        dataset = distance_only_dataset("byte_buggy")
        tx_a = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        tx_b = np.zeros_like(tx_a)
        tx_a[32, 64] = 255.0
        tx_b[196, 173] = 255.0

        distance_a = dataset._distance_channel(tx_a)
        distance_b = dataset._distance_channel(tx_b)

        np.testing.assert_array_equal(distance_a, distance_b)
        self.assertGreater(float(distance_a.min()), 0.0)

    def test_correct_distance_is_centered_on_transmitter(self) -> None:
        dataset = distance_only_dataset("unit_correct")
        tx_a = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        tx_b = np.zeros_like(tx_a)
        tx_a[32, 64] = 255.0
        tx_b[196, 173] = 255.0

        distance_a = dataset._distance_channel(tx_a)
        distance_b = dataset._distance_channel(tx_b)

        self.assertEqual(float(distance_a[32, 64]), 0.0)
        self.assertEqual(float(distance_b[196, 173]), 0.0)
        self.assertFalse(np.array_equal(distance_a, distance_b))

    def test_factorial_specs_change_one_factor_at_a_time(self) -> None:
        self.assertEqual(PREPROCESS_SPECS["byte_buggy"].channel_scale, "byte")
        self.assertEqual(PREPROCESS_SPECS["byte_correct"].channel_scale, "byte")
        self.assertEqual(PREPROCESS_SPECS["unit_buggy"].channel_scale, "unit")
        self.assertEqual(PREPROCESS_SPECS["unit_correct"].channel_scale, "unit")
        self.assertEqual(PREPROCESS_SPECS["byte_buggy"].distance_mode, "buggy")
        self.assertEqual(PREPROCESS_SPECS["unit_buggy"].distance_mode, "buggy")
        self.assertEqual(PREPROCESS_SPECS["byte_correct"].distance_mode, "correct")
        self.assertEqual(PREPROCESS_SPECS["unit_correct"].distance_mode, "correct")


if __name__ == "__main__":
    unittest.main()
