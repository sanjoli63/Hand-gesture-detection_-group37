import unittest

import numpy as np
from skimage.feature import hog

from track_a_spec_baseline import box_iou, unmargin, window_features


class SpecBaselineTests(unittest.TestCase):
    def test_sliced_windows_match_window_hog(self):
        level = np.random.default_rng(0).integers(0, 256, (96, 112), dtype=np.uint8)
        features, corners = map(np.concatenate, zip(*window_features(level, rows_per_chunk=1)))
        self.assertEqual(len(features), 3 * 4)
        for row, (x, y) in zip(features, corners):
            # Interior blocks only: a cropped window has no gradient on its border.
            direct = hog(level[y:y + 64, x:x + 64], orientations=9, pixels_per_cell=(8, 8),
                         cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=False)
            sliced = row.reshape(7, 7, 2, 2, 9)
            np.testing.assert_allclose(sliced[1:-1, 1:-1], direct[1:-1, 1:-1], atol=1e-5)

    def test_unmargin_recovers_the_annotated_box(self):
        np.testing.assert_allclose(unmargin([[90, 180, 210, 420]]), [[100, 200, 200, 400]])
        self.assertAlmostEqual(box_iou([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0], 1 / 3)


if __name__ == "__main__":
    unittest.main()
