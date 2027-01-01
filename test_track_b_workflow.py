import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import joblib
import nbformat
import numpy as np
import pandas as pd
from PIL import Image

import track_b_workflow as workflow


class TrackBWorkflowTests(unittest.TestCase):
    def test_notebook_embeds_current_workflow(self):
        root = Path(__file__).resolve().parent
        notebook = nbformat.read(root / "track_b_kaggle.ipynb", as_version=4)
        code = (root / "track_b_workflow.py").read_text(encoding="utf-8")
        self.assertIn(code, [cell.source for cell in notebook.cells if cell.cell_type == "code"])

    def test_find_nested_kaggle_data_and_report_ambiguous_or_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(FileNotFoundError, "Add Input"):
                workflow.find_data_dir(root)
            dataset = root / "competition-name" / "nested"
            (dataset / "photos" / "train").mkdir(parents=True)
            (dataset / "train.csv").touch()
            (dataset / "crop_recipe.py").touch()
            self.assertEqual(workflow.find_data_dir(root), dataset)
            other = root / "other"
            (other / "photos" / "train").mkdir(parents=True)
            (other / "train.csv").touch()
            (other / "crop_recipe.py").touch()
            with self.assertRaisesRegex(ValueError, "Multiple Track B"):
                workflow.find_data_dir(root)
            self.assertEqual(workflow.find_data_dir(root, dataset), dataset)
            with self.assertRaisesRegex(FileNotFoundError, "Expected train.csv"):
                workflow.find_data_dir(root, root / "missing")

    def test_kernel_configuration_reproduces_candidate_parameters(self):
        baseline = workflow.make_model(5.0, 1.0, 1764)
        wider = workflow.make_model(20.0, 0.5, 1764)
        self.assertEqual(baseline[-1].gamma, "scale")
        self.assertAlmostEqual(wider[-1].gamma, 0.5 / 1764)
        self.assertEqual(wider[-1].C, 20.0)
        with self.assertRaises(ValueError):
            workflow.make_model(1.0, 0.0, 1764)

    def test_larger_candidates_keep_previous_comparison_and_respect_sample_cap(self):
        experiments = workflow.experiment_specs(30000, 2000, (1.0, 5.0, 20.0))
        self.assertIn(("hog_more_data", "hog", 20000, 5.0, 1.0), experiments)
        self.assertIn(("hog_larger_c_5", "hog", 30000, 5.0, 1.0), experiments)
        self.assertIn(("hog_larger_c_20", "hog", 30000, 20.0, 1.0), experiments)
        larger = workflow.experiment_specs(50000, 2000, (1.0, 5.0, 20.0))
        self.assertIn(("hog_larger_c_20", "hog", 30000, 20.0, 1.0), larger)
        self.assertIn(("hog_mid_c_20", "hog", 40000, 20.0, 1.0), larger)
        self.assertIn(("hog_largest_c_20", "hog", 50000, 20.0, 1.0), larger)
        largest = workflow.experiment_specs(65000, 2000, (1.0, 5.0, 20.0))
        self.assertIn(("hog_largest_c_20", "hog", 50000, 20.0, 1.0), largest)
        self.assertIn(("hog_60000_c_20", "hog", 60000, 20.0, 1.0), largest)
        self.assertIn(("hog_max_data_c_20", "hog", 65000, 20.0, 1.0), largest)
        self.assertTrue(all(experiment[2] <= 65000 for experiment in largest))
        limited = workflow.experiment_specs(15000, 2000, (1.0, 5.0, 20.0))
        self.assertTrue(all(experiment[2] <= 15000 for experiment in limited))
        self.assertFalse(any(experiment[0].startswith("hog_larger") for experiment in limited))

    def test_person_split_is_disjoint_and_rejects_missing_people(self):
        frame = pd.DataFrame({
            "image_id": [str(i) for i in range(12)],
            "sign": ["fist", "palm"] * 6,
            "user_id": [i // 2 for i in range(12)],
        })
        train, val = workflow.split_data(frame, "image_id", "sign", "user_id", False, 0.3, 42)
        self.assertFalse(set(train.user_id) & set(val.user_id))
        frame.loc[0, "user_id"] = None
        with self.assertRaisesRegex(ValueError, "must not be missing"):
            workflow.split_data(frame, "image_id", "sign", "user_id", False, 0.3, 42)

    def test_validation_and_submission_preserve_sample_order(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(workflow, "GESTURES", ["fist", "palm"]):
            root = Path(temp)
            train_dir, test_dir = root / "train", root / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            rows = []
            for person in range(8):
                for label in ("fist", "palm"):
                    image_id = f"{person}_{label}"
                    image = np.zeros((40, 50, 3), dtype=np.uint8)
                    if label == "fist":
                        image[5:35, 18:28] = 220
                    else:
                        image[15:25, 5:45] = 220
                    cv2.imwrite(str(train_dir / f"{image_id}.png"), image)
                    rows.append({"image_id": image_id, "sign": label, "user_id": person,
                                 "x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0})
            for image_id in ("z", "a"):
                cv2.imwrite(str(test_dir / f"{image_id}.png"), np.zeros((64, 64, 3), np.uint8))
            frame = pd.DataFrame(rows)
            crop_function = lambda image, box: image.resize((64, 64))
            results, predictions, winner = workflow.run_validation(
                frame, train_dir, max_train=None, small_train=8, max_validation=None,
                c_values=(1.0,), crop_function=crop_function)
            self.assertEqual(len(results), 4)
            self.assertGreater(len(predictions), 0)
            sample_path = root / "sample_submission.csv"
            pd.DataFrame({"id": ["z", "a"], "label": ["", ""]}).to_csv(sample_path, index=False)
            output = root / "output"
            submission = workflow.create_submission(frame, train_dir, sample_path, test_dir, output, winner, crop_function=crop_function)
            self.assertEqual(submission["id"].tolist(), ["z", "a"])
            self.assertEqual(pd.read_csv(output / "submission.csv")["id"].tolist(), ["z", "a"])
            self.assertEqual(set(submission["label"]) - {"fist", "palm"}, set())
            self.assertIn("model", joblib.load(output / "track_b_model.joblib"))
            reused = workflow.predict_with_saved_model(
                output / "track_b_model.joblib", sample_path, test_dir, root / "reused")
            self.assertEqual(reused.to_dict("records"), submission.to_dict("records"))
            self.assertEqual(pd.read_csv(root / "reused" / "submission.csv")["id"].tolist(), ["z", "a"])
            pd.DataFrame({"id": ["z"], "unexpected": [""]}).to_csv(sample_path, index=False)
            with self.assertRaisesRegex(ValueError, "Expected exactly"):
                workflow.create_submission(frame, train_dir, sample_path, test_dir, output, winner)

    def test_invalid_box_and_duplicate_image_ids_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cv2.imwrite(str(root / "image.png"), np.zeros((20, 20, 3), np.uint8))
            with self.assertRaisesRegex(ValueError, "Invalid normalized bounding box"):
                workflow.read_gray(root / "image.png", [0.8, 0.2, 0.5, 0.2])
            cv2.imwrite(str(root / "image.jpg"), np.zeros((20, 20, 3), np.uint8))
            with self.assertRaisesRegex(ValueError, "Ambiguous image ID"):
                workflow.image_index(root)

    def test_training_uses_supplied_recipe_and_test_crop_is_not_recropped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "crop.png"
            Image.new("RGB", (64, 64), (0, 0, 255)).save(path)
            calls = []

            def recipe(image, box):
                calls.append((image.size, box))
                return Image.new("RGB", (64, 64), (255, 0, 0))

            training = workflow.read_gray(path, [0.1, 0.2, 0.3, 0.4], recipe)
            testing = workflow.read_gray(path, crop_function=recipe)
            self.assertEqual(calls, [((64, 64), (0.1, 0.2, 0.3, 0.4))])
            self.assertEqual(training[0, 0], 76)
            self.assertEqual(testing[0, 0], 29)
            with self.assertRaisesRegex(ValueError, "make_crop function is required"):
                workflow.read_gray(path, [0.1, 0.2, 0.3, 0.4])

    def test_load_crop_recipe_from_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "crop_recipe.py"
            path.write_text("def make_crop(image, box):\n    return image.resize((64, 64))\n", encoding="utf-8")
            recipe = workflow.load_crop_recipe(path)
            self.assertEqual(recipe(Image.new("RGB", (10, 20)), (0, 0, 1, 1)).size, (64, 64))
            with self.assertRaises(FileNotFoundError):
                workflow.load_crop_recipe(path.with_name("missing.py"))


if __name__ == "__main__":
    unittest.main()
