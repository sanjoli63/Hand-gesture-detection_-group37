import tempfile
import unittest
from pathlib import Path

import numpy as np

import track_a_refinement as refinement
from track_a_reranker import person_folds


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return np.full(len(features), self.value)


class RefinementTest(unittest.TestCase):
    def test_refine_preserves_or_moves_box_and_clips_to_image(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        box = np.array([10, 10, 40, 50])
        unchanged = [ConstantModel(0) for _ in range(4)]
        np.testing.assert_array_equal(refinement.refine(image, box, unchanged), box)
        shifted = [ConstantModel(0.5), ConstantModel(0), ConstantModel(0), ConstantModel(0)]
        np.testing.assert_array_equal(refinement.refine(image, box, shifted), [18, 10, 48, 50])
        np.testing.assert_array_equal(refinement.refine(image, [80, 10, 100, 50], shifted),
                                      [85, 10, 100, 50])

    def test_reconstructs_first_scores_from_new_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.npz"
            features = np.zeros((2, 5), dtype=np.float32)
            features[:, -3] = [0.1, 0.9]
            np.savez(path, features=features, boxes=np.array([[0, 0, 20, 20], [40, 40, 60, 60]]))
            models = {"ranker": ConstantModel(0), "boxes": [ConstantModel(0) for _ in range(4)]}
            choice = {"strength": 0.5, "blend": 0.0, "fuse": 1}
            result = refinement.selected_training_box(path, models, choice, (100, 100, 3))
        np.testing.assert_array_equal(result, [40, 40, 60, 60])

    def test_cross_folds_keep_each_person_together(self):
        people = {f"image{i}": f"person{i // 3}" for i in range(30)}
        folds = person_folds(list(people), people, folds=refinement.FOLDS)
        for person in set(people.values()):
            self.assertEqual(len({folds[name] for name in people if people[name] == person}), 1)


if __name__ == "__main__":
    unittest.main()
