import tempfile
import unittest
from pathlib import Path

import numpy as np

import track_a_reranker_5000 as larger


class LargerTrainingTest(unittest.TestCase):
    def test_added_images_skip_used_images_and_validation_people(self):
        people = {f"image{i}": f"person{i % 4}" for i in range(40)}
        added = larger.additional_ids(people, ["image0", "image4"], ["image1"], 10)
        self.assertEqual(len(set(added)), 10)
        self.assertFalse({"image0", "image4"} & set(added))
        self.assertNotIn("person1", {people[name] for name in added})

    def test_both_mirrored_layouts_give_the_same_matrix(self):
        features = np.arange(3 * larger.ROW_SIZE, dtype=np.float32).reshape(3, -1)
        quality = np.array([.8, .1, .5], dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder:
            old, extra, new = (Path(folder) / f"{name}.npz" for name in ("old", "extra", "new"))
            np.savez(old, features=features, quality=quality)
            np.savez(extra, mirrored=-features)
            np.savez(new, features=features, quality=quality, mirrored=-features[[0, 2]])
            matrix, target = larger.training_matrix([(old, extra), (new, new)])
        expected = np.concatenate([features, -features[[0, 2]]])
        np.testing.assert_array_equal(matrix, np.concatenate([expected, expected]))
        np.testing.assert_allclose(target, [.8, .1, .5, .8, .5] * 2)


if __name__ == "__main__":
    unittest.main()
