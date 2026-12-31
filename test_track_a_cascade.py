import unittest

import numpy as np

import track_a_cascade as cascade


class CascadeTest(unittest.TestCase):
    def test_jittered_boxes_stay_inside_the_image(self):
        boxes = np.array([[0, 0, 20, 30], [80, 70, 100, 100]])
        result = cascade.jitter(boxes, 50, (100, 100, 3), np.random.default_rng(0))
        self.assertEqual(result.shape, (100, 4))
        self.assertTrue((result >= 0).all() and (result <= 100).all())
        self.assertTrue((result[:, 2:] > result[:, :2]).all())
        self.assertGreater(len(np.unique(result, axis=0)), 50)

    def test_mirroring_twice_restores_rows_and_targets(self):
        image = np.random.default_rng(0).integers(0, 255, (60, 80, 3), np.uint8)
        boxes = np.array([[5, 10, 40, 50]])
        width = cascade.crop_features(image, boxes[0]).size + cascade.improve.FIRST_SIZE + 1
        rows = np.zeros((1, width), np.float32)
        rows[0, :-cascade.improve.FIRST_SIZE - 1] = cascade.crop_features(image, boxes[0])
        rows[0, -cascade.improve.FIRST_SIZE - 1:] = np.linspace(0, 1, cascade.improve.FIRST_SIZE + 1)
        deltas = np.array([[.1, .2, .3, .4]], np.float32)
        once, mirrored_deltas = cascade.mirrored(image, boxes, rows, deltas)
        np.testing.assert_allclose(mirrored_deltas, [[-.1, .2, .3, .4]])
        flipped = image[:, ::-1].copy()
        twice, restored = cascade.mirrored(flipped, np.array([[40, 10, 75, 50]]), once, mirrored_deltas)
        np.testing.assert_allclose(twice, rows, atol=1e-6)
        np.testing.assert_allclose(restored, deltas)


if __name__ == "__main__":
    unittest.main()
