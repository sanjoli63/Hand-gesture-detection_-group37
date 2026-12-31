import tempfile
import unittest
from pathlib import Path

import numpy as np

from track_a_selective_ranker import WORDS, load_training_cache, proposal_features, sampled_indices


class SelectiveRankerTests(unittest.TestCase):
    def test_training_sampling_excludes_low_iou_hand_overlap(self):
        quality = np.asarray([.7, .3, .04, 0., 0.])
        overlaps = np.asarray([True, True, True, False, False])
        chosen = sampled_indices(quality, overlaps, "image")
        self.assertEqual(set(chosen), {0, 1, 3, 4})
        np.testing.assert_array_equal(chosen, sampled_indices(quality, overlaps, "image"))

    def test_spatial_features_use_only_keypoints_inside_box(self):
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        boxes = np.asarray([[0, 0, 10, 10]], dtype=np.int32)
        points = np.asarray([[2, 2], [8, 8], [15, 15]], dtype=np.float32)
        words = np.asarray([1, 2, 3], dtype=np.int32)
        result = proposal_features(image, boxes, points, words)
        self.assertEqual(result.shape, (1, WORDS * 5 + 13))
        self.assertEqual(result[0, 1], .5)
        self.assertEqual(result[0, 2], .5)
        self.assertEqual(result[0, 3], 0)
        self.assertEqual(result[0, WORDS + 1], 1)
        self.assertEqual(result[0, 4 * WORDS + 2], 1)

    def test_training_checkpoint_rejects_changed_image(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.npz"
            np.savez_compressed(path, key="key", image_id="image", image_hash="original",
                                boxes=np.asarray([[0, 0, 2, 2]]), quality=np.asarray([.5]),
                                points=np.empty((0, 2)), descriptors=np.empty((0, 128)))
            load_training_cache(path, "key", "image", "original")
            with self.assertRaisesRegex(ValueError, "provenance"):
                load_training_cache(path, "key", "image", "changed")


if __name__ == "__main__":
    unittest.main()
