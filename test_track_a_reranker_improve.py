import unittest

import numpy as np

import track_a_reranker_improve as improve


class ImproveTest(unittest.TestCase):
    def test_box_correction_recovers_the_target(self):
        boxes = np.array([[10, 10, 50, 70], [100, 100, 160, 140]])
        targets = np.array([[14, 8, 58, 66], [90, 105, 150, 150]])
        deltas = improve.box_deltas(boxes, targets)
        np.testing.assert_allclose(improve.apply_deltas(boxes, deltas, 1., (400, 400)), targets)
        np.testing.assert_allclose(improve.apply_deltas(boxes, deltas, 0., (400, 400)), boxes)

    def test_mirrored_first_features_match_a_flipped_layout(self):
        points = np.array([[12., 12.], [18., 40.], [35., 15.], [38., 45.]], dtype=np.float32)
        words = np.array([1, 2, 3, 4])
        image = np.zeros((60, 100, 3), dtype=np.uint8)
        flipped_points = points.copy()
        flipped_points[:, 0] = 100 - points[:, 0]
        original = improve.proposal_features(image, np.array([[10, 10, 40, 50]]), points, words)
        flipped = improve.proposal_features(image, np.array([[60, 10, 90, 50]]), flipped_points, words)
        np.testing.assert_allclose(improve.mirror_first_features(original), flipped, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
