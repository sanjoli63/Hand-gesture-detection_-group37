import unittest

import numpy as np
import pandas as pd

from track_a_proposal_oracle import baseline_values, best_quality, summarize


class ProposalOracleTests(unittest.TestCase):
    def test_quality_handles_empty_and_finds_matching_hand(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        group = pd.DataFrame([{"image_id": "a", "x": 10, "y": 20, "w": 30, "h": 40}])
        self.assertEqual(best_quality(image, group, []), 0.0)
        self.assertEqual(best_quality(image, group, [(10, 20, 40, 60)]), 1.0)

    def test_baseline_requires_matching_image_and_consistent_oracles(self):
        rows = [{"id": "a", "user_id": "p", "method": method,
                 "full_oracle_iou": .8, "top_oracle_iou": .6}
                for method in ("svm", "quality_hist_gradient_combined", "xgb_pairwise")]
        checkpoint = {"signature": "run", "image_hash": "image", "model_hash": "model", "rows": rows}
        self.assertEqual(baseline_values(checkpoint, "a", "image", "run", "model", "p"), (.8, .6))
        with self.assertRaisesRegex(ValueError, "provenance"):
            baseline_values(checkpoint, "a", "changed", "run", "model", "p")
        rows[1]["top_oracle_iou"] = .4
        with self.assertRaisesRegex(ValueError, "oracle"):
            baseline_values(checkpoint, "a", "image", "run", "model", "p")

    def test_summary_compares_union_to_full_baseline(self):
        row = {"best_iou": {"top_100_svm": .2, "full_svm": .4,
                            "edge_contours": .3, "colour_contours": .1,
                            "selective_search_fast": .8, "top_100_plus_classical": .8,
                            "full_svm_plus_classical": .8},
               "counts": {"edge_contours": 2, "colour_contours": 3, "selective_search_fast": 4},
               "seconds": {"edge_contours": 1, "colour_contours": 2, "selective_search_fast": 3}}
        report = summarize([row], 400)
        self.assertEqual(report["completed_images"], 1)
        self.assertEqual(report["metrics"]["full_svm_plus_classical"]["recall_0_75"], 1.0)
        self.assertEqual(report["full_union_improves_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
