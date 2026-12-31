import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import cv2

import track_a_reranker as reranker
from track_a_proposal_oracle import selective_search_boxes
from track_a_ranker_v2 import cache_file


class Scorer:
    """Scores by content, not position: selective search returns boxes in random order."""

    def predict(self, features):
        return features.astype(np.float64) @ np.random.default_rng(0).random(features.shape[1])


class Vocabulary:
    def predict(self, descriptors):
        return np.zeros(len(descriptors), dtype=np.int32)


class RerankerTest(unittest.TestCase):
    def test_shortlist_drops_near_duplicates(self):
        boxes = np.array([[0, 0, 100, 100], [0, 0, 100, 98], [200, 200, 300, 300]])
        kept = reranker.top_candidates(boxes, np.array([.9, .8, .1]))
        self.assertEqual(kept.tolist(), [0, 2])

    def test_fusion_moves_only_towards_overlapping_strong_boxes(self):
        boxes = np.array([[0, 0, 100, 100], [0, 0, 100, 80], [500, 500, 600, 600]])
        scores = np.array([.6, .6, .59])
        fused = reranker.final_box(boxes, scores, scores, 1., 3)
        np.testing.assert_allclose(fused, [0, 0, 100, 90])
        np.testing.assert_allclose(reranker.final_box(boxes, scores, scores, 1., 1), boxes[0])

    def test_folds_keep_people_together(self):
        people = {f"image{i}": f"person{i // 2}" for i in range(12)}
        folds = reranker.person_folds(list(people), people)
        self.assertEqual(set(folds.values()), {0, 1, 2})
        self.assertTrue(all(folds[f"image{i}"] == folds[f"image{i + 1}"] for i in range(0, 12, 2)))

    def test_extracted_training_rows_match_prediction(self):
        image = np.random.default_rng(0).integers(0, 255, (160, 200, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image_file = root / "one.png"
            cv2.imwrite(str(image_file), image)
            reranker.configure_opencv()
            boxes = np.asarray(selective_search_boxes(image), dtype=np.int32)
            points, descriptors = reranker.sift_image(image)
            np.savez_compressed(cache_file(root, "one"), key="k", image_id="one",
                                image_hash=reranker.digest(image_file), boxes=boxes,
                                quality=np.linspace(0, 1, len(boxes), dtype=np.float32),
                                overlaps=np.ones(len(boxes), dtype=bool), points=points,
                                descriptors=descriptors.astype(np.uint8))
            joblib.dump((Vocabulary(), Scorer()), root / "first.joblib")
            output = root / "sample.npz"
            reranker.training_job("one", image_file, root, "k", root / "first.joblib", output)
            with np.load(output) as saved:
                trained = saved["features"]
            seen = {}

            class Second:
                def predict(self, features):
                    seen["features"] = features
                    return np.zeros(len(features))

            _, box, _, shortlist = reranker.predict(
                image, Vocabulary(), Scorer(), {"model": Second(), "blend": .5, "fuse": 5})
        self.assertLessEqual(len(shortlist), reranker.TOP_N)
        self.assertEqual(box.shape, (4,))
        np.testing.assert_allclose(seen["features"], trained)


if __name__ == "__main__":
    unittest.main()
