import unittest

import numpy as np

from track_a_ranker_v2 import person_bootstrap, sample_grades, split_by_person


class RankerV2Tests(unittest.TestCase):
    def test_samples_are_nested_and_skip_low_iou_hand_overlap(self):
        quality = np.asarray([.7] * 4 + [.3] * 4 + [.04] + [0.] * 4)
        overlaps = np.asarray([True] * 9 + [False] * 4)
        samples = sample_grades(quality, overlaps, "image", sizes=(2, 10))
        self.assertEqual(len(samples[2]), 6)
        self.assertLessEqual(set(samples[2]), set(samples[10]))
        self.assertNotIn(8, samples[10])

    def test_tuning_split_keeps_each_person_on_one_side(self):
        people = {f"image{i}": f"person{i // 3}" for i in range(30)}
        fit, tune = split_by_person(list(people), people)
        self.assertEqual(len(fit) + len(tune), 30)
        self.assertGreaterEqual(len(tune), 6)
        self.assertFalse({people[n] for n in fit} & {people[n] for n in tune})

    def test_bootstrap_gain_is_paired_by_image(self):
        rows = [{"id": str(i), "user_id": str(i % 3), "method": method, "iou": value}
                for i in range(6) for method, value in (("new", .1 * i + .2), ("old", .1 * i))]
        result = person_bootstrap(rows, "new", "old", draws=100)
        self.assertAlmostEqual(result["mean_iou_gain"], .2)
        np.testing.assert_allclose(result["ci95"], [.2, .2])


if __name__ == "__main__":
    unittest.main()
