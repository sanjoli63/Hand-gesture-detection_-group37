import hashlib
import json
import random
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern

import track_a_detector


class NotebookDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("track_a_kaggle_inference.ipynb")
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cls.namespace = {
            "np": np, "cv2": cv2, "hog": hog,
            "local_binary_pattern": local_binary_pattern,
        }
        detector_cell = next(cell for cell in notebook["cells"]
                             if cell["cell_type"] == "code"
                             and "def feature(crop, mode='hog')" in "".join(cell["source"]))
        exec("".join(detector_cell["source"]), cls.namespace)

    def test_notebook_features_match_shared_detector(self):
        image = np.random.default_rng(42).integers(0, 256, (50, 70, 3), dtype=np.uint8)
        for mode in ("hog", "rich"):
            with self.subTest(mode=mode):
                np.testing.assert_array_equal(
                    self.namespace["feature"](image, mode), track_a_detector.feature(image, mode))
        np.testing.assert_array_equal(
            self.namespace["classifier_feature"](image), track_a_detector.classifier_feature(image))

    def test_notebook_selection_matches_shared_detector(self):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        image[:, :, 0] = np.arange(10)
        boxes = np.asarray([[0, 0, 1, 2], [1, 0, 2, 2], [2, 0, 3, 2]])
        scores = np.asarray([.7, .9, .8])

        class Classifier:
            def decision_function(self, vectors):
                return vectors[:, 0]

        class Regressor:
            def predict(self, vectors):
                return np.zeros((len(vectors), 4))

        def fake_feature(crop):
            return np.asarray([crop[0, 0, 0]])

        with patch.dict(self.namespace, {"svm_candidates": lambda *args: (boxes, scores),
                                         "classifier_feature": fake_feature}), \
                patch.object(track_a_detector, "svm_candidates", return_value=(boxes, scores)), \
                patch.object(track_a_detector, "classifier_feature", side_effect=fake_feature):
            expected = track_a_detector.detect_classical(image, object(), Classifier(), Regressor(), top_k=2)
            actual = self.namespace["detect_classical"](image, object(), Classifier(), Regressor(), 80, 1.25, 2)
        self.assertEqual(actual, expected)


class NotebookRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("track_a_kaggle_inference.ipynb")
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cell = next(cell for cell in notebook["cells"]
                    if cell["cell_type"] == "code"
                    and "def restore_saved_chunks(" in "".join(cell["source"]))
        cls.namespace = {
            "Path": Path,
            "digest": lambda file: hashlib.sha256(file.read_bytes()).hexdigest(),
        }
        exec("".join(cell["source"]), cls.namespace)

    def test_restores_existing_chunks_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "saved", root / "working"
            source.mkdir()
            names = ["chunk_0000.csv", "chunk_0000.csv.meta.json",
                     "chunk_0001.csv", "chunk_0001.csv.meta.json",
                     "chunk_0007.csv.checkpoint.json"]
            for name in names:
                (source / name).write_bytes(name.encode())
            restore = self.namespace["restore_saved_chunks"]
            restore(source, target, required_completed=2)
            restore(source, target, required_completed=2)
            for name in names:
                self.assertEqual((target / name).read_bytes(), name.encode())

    def test_missing_checkpoint_and_conflict_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "saved", root / "working"
            source.mkdir()
            target.mkdir()
            (source / "chunk_0000.csv").write_bytes(b"saved")
            (source / "chunk_0000.csv.meta.json").write_bytes(b"metadata")
            restore = self.namespace["restore_saved_chunks"]
            with self.assertRaises(FileNotFoundError):
                restore(source, target, required_completed=1)
            (source / "chunk_0007.csv.checkpoint.json").write_bytes(b"checkpoint")
            (target / "chunk_0000.csv").write_bytes(b"existing")
            with self.assertRaises(ValueError):
                restore(source, target, required_completed=1)
            self.assertEqual((target / "chunk_0000.csv").read_bytes(), b"existing")
            self.assertFalse((target / "chunk_0000.csv.meta.json").exists())

    def test_sequential_run_checkpoints_and_logs_failed_image(self):
        path = Path(__file__).with_name("track_a_kaggle_inference.ipynb")
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cell = next(cell for cell in notebook["cells"]
                    if cell["cell_type"] == "code" and "def run_chunk():" in "".join(cell["source"]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, output = root / "images", root / "output"
            images.mkdir()
            for name in ("a.jpg", "b.jpg"):
                (images / name).write_bytes(b"image")

            def predict(file):
                if file.stem == "b":
                    raise ValueError("unreadable image")
                return {"id": file.stem, "x": .1, "y": .2, "w": .3, "h": .4}

            namespace = {
                "Path": Path, "np": np, "pd": pd, "json": json, "time": time, "hashlib": hashlib,
                "cv2": SimpleNamespace(useOptimized=lambda: False),
                "COLUMNS": ["id", "x", "y", "w", "h"],
                "CHUNK_INDEX": 0, "CHUNK_SIZE": 2, "CHECKPOINT_EVERY": 1,
                "WORKERS": 1, "STRIDE": 80, "TOP_K": 100, "PYRAMID": 1.25,
                "TEST_DIR": images, "OUTPUT_DIR": output,
                "run_signature_for": lambda files: "same",
                "predict_image": predict,
            }
            exec("".join(cell["source"]), namespace)
            namespace["run_signature_for"] = lambda files: "same"
            with patch("builtins.print") as log:
                with self.assertRaisesRegex(ValueError, "unreadable image"):
                    namespace["run_chunk"]()
            checkpoint = output / "chunk_0000.csv.checkpoint.json"
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
            self.assertEqual(state["rows"][0]["id"], "a")
            self.assertEqual(state["opencv_backends"], ["unoptimized"])
            self.assertTrue(any("Processing image: b.jpg" in str(call) for call in log.call_args_list))
            state.pop("opencv_backends")
            checkpoint.write_text(json.dumps(state), encoding="utf-8")
            namespace["predict_image"] = lambda file: {
                "id": file.stem, "x": .1, "y": .2, "w": .3, "h": .4,
            }
            namespace["run_chunk"]()
            report = json.loads((output / "chunk_0000.csv.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(report["opencv_backends"], ["not_recorded", "unoptimized"])


class NotebookExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("track_a_kaggle_inference.ipynb")
        cls.notebook = json.loads(path.read_text(encoding="utf-8"))
        cell = next(cell for cell in cls.notebook["cells"]
                    if cell["cell_type"] == "code" and "def experiment_split():" in "".join(cell["source"]))
        cls.namespace = {"np": np, "pd": pd, "hashlib": hashlib, "Path": Path}
        exec("".join(cell["source"]), cls.namespace)

    def test_split_excludes_every_prior_validation_person(self):
        people = [f"person{i}" for i in range(10)]
        shuffled = sorted(people)
        random.Random(42).shuffle(shuffled)
        old, fresh = shuffled[:2]
        rows = []
        for person in people:
            count = 500 if person == old else 400 if person == fresh else 1
            for index in range(count):
                rows.append({"image_id": f"{person}_{index}", "user_id": person,
                             "x": .1, "y": .1, "w": .2, "h": .2})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotations, prior, heldout = root / "train.csv", root / "prior.csv", root / "heldout.csv"
            pd.DataFrame(rows).to_csv(annotations, index=False)
            pd.DataFrame({"id": [f"{old}_{i}" for i in range(500)]}).to_csv(prior, index=False)
            pd.DataFrame({"user_id": [old, fresh]}).to_csv(heldout, index=False)
            sha = lambda file: hashlib.sha256(file.read_bytes()).hexdigest()
            baseline = {"train_users": list(set(people) - {old, fresh}),
                        "config": {"seed": 42, "validation_person_fraction": .2,
                                   "annotation_sha256": sha(annotations),
                                   "validation_csv_sha256": sha(prior)}}
            values = {"MODEL_PATH": root / "svm.joblib", "ANNOTATIONS_PATH": annotations,
                      "PRIOR_VALIDATION_PATH": prior, "HELDOUT_USERS_PATH": heldout,
                      "EXPERIMENT_SEED": 42, "TRAIN_IMAGE_COUNT": 3, "VALIDATION_IMAGE_COUNT": 400,
                      "digest": sha, "joblib": SimpleNamespace(load=lambda path: baseline)}
            with patch.dict(self.namespace, values):
                train, validation, mapping, _ = self.namespace["experiment_split"]()
                baseline["train_users"].append(fresh)
                with self.assertRaisesRegex(ValueError, "overlap"):
                    self.namespace["experiment_split"]()
            self.assertEqual(len(validation), 400)
            self.assertEqual(set(mapping.loc[validation]), {fresh})
            self.assertFalse(set(mapping.loc[train]) & set(mapping.loc[validation]))
            self.assertNotIn(old, set(mapping.loc[validation]))

    def test_training_mines_quality_and_excludes_all_overlapping_hard_negatives(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        group = pd.DataFrame([
            {"image_id": "one", "x": 0., "y": 0., "w": .5, "h": .5},
            {"image_id": "one", "x": .6, "y": .6, "w": .3, "h": .3},
        ])
        boxes = np.asarray([[0, 0, 50, 50], [0, 0, 100, 100], [60, 60, 90, 90], [50, 0, 100, 40]])
        scores = np.asarray([.7, .8, .9, 1.])
        values = {"EXPERIMENT_SEED": 42, "STRIDE": 80, "PYRAMID": 1.25, "EXPERIMENT_TOP_K": 100,
                  "experiment_image_path": lambda image_id: Path("unused"),
                  "cv2": SimpleNamespace(imread=lambda path: image),
                  "svm_candidates": lambda *args: (boxes, scores),
                  "classifier_feature": lambda crop: np.asarray([1.])}
        with patch.dict(self.namespace, values):
            _, quality, labels, _ = self.namespace["experiment_training_sample"]("one", group, object())
        self.assertEqual(sum(labels == 1), 2)
        self.assertEqual(sum(labels == -1), 1)
        self.assertEqual(sum(labels == 0), 1)
        self.assertTrue(np.all(quality[labels == 0] == 0))

    def test_submission_cells_are_gated(self):
        for target in ("restore_saved_chunks(RECOVERY_DIR", "submission = merge_submission()"):
            source = next("".join(cell["source"]) for cell in self.notebook["cells"]
                          if cell["cell_type"] == "code" and target in "".join(cell["source"]))
            self.assertTrue(source.startswith("if MODE == 'submission':\n"))

    def test_quality_submission_uses_quality_plus_normalized_svm_score(self):
        cell = next(cell for cell in self.notebook["cells"]
                    if cell["cell_type"] == "code" and "def choose_quality_box(" in "".join(cell["source"]))
        namespace = {"np": np, "MODE": "experiment", "STRIDE": 80, "PYRAMID": 1.25, "EXPERIMENT_TOP_K": 3,
                     "svm_candidates": lambda *args: (
                         np.asarray([[0, 0, 10, 10], [10, 10, 20, 20], [20, 20, 30, 30]]),
                         np.asarray([.1, .9, .5])),
                     "experiment_features": lambda image, boxes, scores: np.zeros((len(boxes), 1))}
        exec("".join(cell["source"]), namespace)

        class QualityModel:
            n_features_in_ = 1

            def predict(self, vectors):
                return np.asarray([.3, .1, .1])

        selected = namespace["choose_quality_box"](np.zeros((40, 40, 3), dtype=np.uint8),
                                                   object(), QualityModel())
        np.testing.assert_array_equal(selected, [0, 0, 10, 10])

    def test_summary_reports_candidate_oracle_and_signed_gap(self):
        cell = next(cell for cell in self.notebook["cells"]
                    if cell["cell_type"] == "code" and "def experiment_summary_metrics(" in "".join(cell["source"]))
        namespace = {"MODE": "submission"}
        exec("".join(cell["source"]), namespace)
        rows = pd.DataFrame({"iou": [.2, .8], "top_oracle_iou": [.6, .7],
                             "full_oracle_iou": [.9, .8], "overlaps_hand": [True, False],
                             "seconds": [2., 4.]})
        metrics = namespace["experiment_summary_metrics"](rows)
        self.assertAlmostEqual(metrics["mean_full_candidate_best_iou"], .85)
        self.assertAlmostEqual(metrics["mean_top_candidate_best_iou"], .65)
        self.assertAlmostEqual(metrics["mean_top_candidate_minus_selected_iou"], .15)

    def test_xgboost_reuses_compatible_per_image_candidates(self):
        cell = next(cell for cell in self.notebook["cells"]
                    if cell["cell_type"] == "code" and "def xgb_get_candidates(" in "".join(cell["source"]))
        namespace = {"MODE": "experiment", "np": np, "hashlib": hashlib}
        exec("".join(cell["source"]), namespace)
        namespace["XGB_REFERENCE_SIGNATURE"] = "reference"
        image_id = "train-one"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference"
            legacy = reference / "training_cache"
            cache = root / "shared"
            legacy.mkdir(parents=True)
            cache.mkdir()
            name = hashlib.sha256(image_id.encode()).hexdigest() + ".npz"
            np.savez_compressed(legacy / name, signature="reference", image_id=image_id,
                                image_hash="original", X=np.ones((2, 6), dtype=np.float32),
                                quality=np.asarray([0., .6]), labels=np.asarray([0, 1]),
                                deltas=np.zeros((2, 4), dtype=np.float32))
            settings = {"train": [image_id], "images": {image_id: "original"}}
            values, origin = namespace["xgb_get_candidates"](
                image_id, None, None, "original", cache, "extraction-key", reference, settings)
            self.assertEqual(origin, "reused")
            np.testing.assert_array_equal(values[1], [0., .6])
            _, origin = namespace["xgb_get_candidates"](
                image_id, None, None, "original", cache, "extraction-key", reference, settings)
            self.assertEqual(origin, "cached")
            with self.assertRaisesRegex(ValueError, "provenance"):
                namespace["xgb_get_candidates"](
                    image_id, None, None, "changed", cache, "extraction-key", reference, settings)

    def test_xgboost_iou_grades_are_ordered(self):
        cell = next(cell for cell in self.notebook["cells"]
                    if cell["cell_type"] == "code" and "def xgb_ranking_labels(" in "".join(cell["source"]))
        namespace = {"MODE": "experiment", "np": np}
        exec("".join(cell["source"]), namespace)
        labels = namespace["xgb_ranking_labels"](np.asarray([0., .1, .3, .5, .75]))
        np.testing.assert_array_equal(labels, [0, 1, 2, 3, 4])

    def test_interrupted_model_save_resumes_without_retraining(self):
        cell = next(cell for cell in self.notebook["cells"]
                    if cell["cell_type"] == "code" and "def recover_interrupted_experiment(" in "".join(cell["source"]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "experiments" / "same"
            run.mkdir(parents=True)
            (run / "settings.json").write_text("{}", encoding="utf-8")
            temporary = run / "experimental_models.joblib.tmp"
            temporary.write_bytes(b"saved model")
            names = {"classifier_extra_trees", "classifier_random_forest", "classifier_hist_gradient",
                     "quality_ridge", "quality_extra_trees", "quality_hist_gradient", "box_ridge", "box_extra_trees"}
            artifact = {"signature": "same", "training_ids": ["train"], "validation_ids": ["validation"],
                        "models": {name: object() for name in names}, "candidate_count": 1}
            fake = lambda *args: None
            namespace = {
                "MODE": "submission", "OUTPUT_DIR": root, "json": json, "np": np, "pd": pd,
                "hashlib": hashlib, "warnings": __import__("warnings"), "InconsistentVersionWarning": Warning,
                "cv2": SimpleNamespace(setNumThreads=fake, setUseOptimized=fake, useOptimized=lambda: False,
                                       __version__="test"),
                "sklearn": SimpleNamespace(__version__="test"), "skimage": SimpleNamespace(__version__="test"),
                "joblib": SimpleNamespace(load=lambda path: artifact, __version__="test"),
                "inspect": SimpleNamespace(getsource=lambda function: "source"), "stable_hash": lambda value: "same",
                "digest": lambda path: "hash", "load_models": fake, "experiment_split": lambda: (["train"], ["validation"], None, None),
                "experiment_image_path": lambda name: root / name,
                "MODEL_PATH": root, "CLASSIFIER_PATH": root, "REGRESSOR_PATH": root, "ANNOTATIONS_PATH": root,
                "PRIOR_VALIDATION_PATH": root, "HELDOUT_USERS_PATH": root, "WINDOW": 64, "DETECTION_SHAPES": (),
                "STRIDE": 80, "PYRAMID": 1.25, "EXPERIMENT_TOP_K": 200, "EXPERIMENT_SEED": 42,
            }
            for name in ("feature", "classifier_feature", "svm_candidates", "apply_delta", "experiment_truth_boxes",
                         "experiment_quality", "experiment_features", "experiment_deltas", "experiment_training_sample",
                         "experiment_fit"):
                namespace[name] = fake
            exec("".join(cell["source"]), namespace)
            with patch("sklearn.utils.validation.check_is_fitted"):
                namespace["recover_interrupted_experiment"]("same")
            self.assertTrue((run / "experimental_models.joblib").is_file())
            self.assertFalse(temporary.exists())


if __name__ == "__main__":
    unittest.main()
