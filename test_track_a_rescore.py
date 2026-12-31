import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import track_a_rescore as rescore


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return np.full(len(features), self.value)


class RescoreTest(unittest.TestCase):
    def test_integer_boxes_stay_valid_at_image_edges(self):
        boxes = np.array([[-0.4, -0.3, 0.1, 0.1], [99.7, 99.8, 100, 100]])
        actual = rescore.integer_boxes(boxes, (100, 100, 3))
        np.testing.assert_array_equal(actual, [[0, 0, 1, 1], [99, 99, 100, 100]])

    def test_stratified_sampling_is_reproducible_and_includes_each_quality_grade(self):
        quality = np.array([0.8] * 20 + [0.2] * 20 + [0.0] * 20)
        indices = rescore.sampled_indices(quality, "image")
        self.assertEqual(len(indices), 24)
        np.testing.assert_array_equal(indices, rescore.sampled_indices(quality, "image"))
        for expected in (0.8, 0.2, 0.0):
            self.assertEqual(int((quality[indices] == expected).sum()), 8)

    def test_second_correction_is_applied_after_scoring(self):
        boxes = np.array([[10, 10, 30, 30], [50, 50, 70, 70]])
        features = np.array([[1], [2]])
        ranker = ConstantModel(0.5)
        corrections = [ConstantModel(0.5), ConstantModel(0), ConstantModel(0), ConstantModel(0)]
        actual = rescore.scored_box(boxes, features, ranker, corrections, 0.5, 1, (100, 100, 3))
        np.testing.assert_allclose(actual, [15, 10, 35, 30])

    def test_generate_row_scores_corrected_not_original_boxes(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        features = np.zeros((1, 5), dtype=np.float32)
        original = np.array([[10, 10, 30, 30]])
        models = {"ranker": ConstantModel(0.8),
                  "boxes": [ConstantModel(0.5), ConstantModel(0), ConstantModel(0), ConstantModel(0)]}
        choice = {"strength": 0.5, "blend": 1.0, "fuse": 1}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.npz"
            np.savez(path, boxes=original, features=features)
            with patch.object(rescore, "corrected_features",
                              side_effect=lambda image, boxes, vocabulary, first: (boxes, features)), \
                 patch.object(rescore, "boxes_and_quality",
                              return_value=(np.array([[15, 10, 35, 30]]), np.array([1.0]), None)):
                row = rescore.generate_row(image, None, path, models, choice, None, None)
        np.testing.assert_allclose(row["boxes"], [[15, 10, 35, 30]])
        np.testing.assert_allclose(row["targets"], np.zeros((1, 4)))


if __name__ == "__main__":
    unittest.main()
