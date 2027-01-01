"""Classical Track B training, person-disjoint validation and submission helpers."""

from pathlib import Path
import importlib.util
import os
import time

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


GESTURES = [
    "call", "dislike", "fist", "four", "grabbing", "grip", "one", "palm",
    "peace", "point", "rock", "stop", "three_gun", "thumb_index", "two_up",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_data_dir(search_root, explicit_path=None):
    def is_track_b(path):
        return (path / "train.csv").is_file() and (path / "crop_recipe.py").is_file() and (path / "photos" / "train").is_dir()

    if explicit_path:
        path = Path(explicit_path).expanduser()
        if not is_track_b(path):
            raise FileNotFoundError(
                f"Track B training files not found in {path}. Expected train.csv, crop_recipe.py and photos/train."
            )
        return path

    search_root = Path(search_root)
    if not search_root.is_dir():
        raise FileNotFoundError(f"Data search directory does not exist: {search_root}")
    matches = []

    def fail_on_error(error):
        raise error

    for current, directories, _ in os.walk(search_root, followlinks=True, onerror=fail_on_error):
        path = Path(current)
        if is_track_b(path):
            matches.append(path)
            directories.clear()
        elif len(path.relative_to(search_root).parts) >= 6:
            directories.clear()
        else:
            directories[:] = [name for name in directories if name not in ("photos", "test")]
    if not matches:
        entries = sorted(item.name for item in search_root.iterdir())
        raise FileNotFoundError(
            f"No Track B training data found under {search_root}. Attach the Track B competition "
            f"using Kaggle's Add Input, or set DATA_DIR_OVERRIDE to the data folder. "
            f"Top-level inputs: {entries}"
        )
    if len(matches) > 1:
        raise ValueError(f"Multiple Track B data folders found: {matches}. Set DATA_DIR_OVERRIDE explicitly.")
    return matches[0]


def image_index(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Image directory not found: {folder}")
    result = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            for key in {path.name, path.stem}:
                if key in result and result[key] != path:
                    raise ValueError(f"Ambiguous image ID {key}: {result[key]} and {path}")
                result[key] = path
    if not result:
        raise ValueError(f"No images found in {folder}")
    return result


def image_path(value, index):
    name = str(value).replace("\\", "/").rsplit("/", 1)[-1]
    for key in (name, Path(name).stem):
        if key in index:
            return index[key]
    raise FileNotFoundError(f"No image matches ID {value!r}")


def load_crop_recipe(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Track B crop recipe not found: {path}")
    spec = importlib.util.spec_from_file_location("track_b_crop_recipe", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Track B crop recipe: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "make_crop", None)):
        raise ValueError(f"Track B crop recipe does not define make_crop: {path}")
    return module.make_crop


def read_gray(path, box=None, crop_function=None):
    if box is not None:
        x, y, w, h = np.asarray(box, dtype=float)
        if not np.isfinite([x, y, w, h]).all() or x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1.00001 or y + h > 1.00001:
            raise ValueError(f"Invalid normalized bounding box for {path}: {box}")
        if crop_function is None:
            raise ValueError("The Track B make_crop function is required for training photos")
    with Image.open(path) as image:
        crop = crop_function(image, (x, y, w, h)) if box is not None else image
        if crop.size != (64, 64):
            raise ValueError(f"Expected a 64x64 crop for {path}, got {crop.size}")
        return cv2.cvtColor(np.asarray(crop.convert("RGB")), cv2.COLOR_RGB2GRAY)


def features(gray, kind):
    if kind == "pixels":
        return cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0
    if kind == "hog":
        hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        return hog.compute(gray).ravel().astype(np.float32)
    raise ValueError(f"Unknown feature type: {kind}")


def feature_matrices(frame, index, image_column, use_boxes, kinds=("pixels", "hog"), crop_function=None):
    matrices = {kind: [] for kind in kinds}
    common_seconds = 0.0
    feature_seconds = {kind: 0.0 for kind in kinds}
    for i, (_, row) in enumerate(frame.iterrows(), 1):
        started = time.perf_counter()
        box = row[["x", "y", "w", "h"]].to_numpy(dtype=float) if use_boxes else None
        gray = read_gray(image_path(row[image_column], index), box, crop_function)
        common_seconds += time.perf_counter() - started
        for kind in kinds:
            started = time.perf_counter()
            matrices[kind].append(features(gray, kind))
            feature_seconds[kind] += time.perf_counter() - started
        if i % 1000 == 0:
            print(f"Extracted {i}/{len(frame)} images", flush=True)
    if not len(frame):
        raise ValueError("No images to process")
    return ({kind: np.vstack(values) for kind, values in matrices.items()},
            {kind: common_seconds + seconds for kind, seconds in feature_seconds.items()})


def sample_rows(frame, count, seed):
    if count is not None and count <= 0:
        raise ValueError("Sample sizes must be positive or None")
    return frame.sample(n=min(count, len(frame)), random_state=seed) if count else frame.sample(frac=1, random_state=seed)


def split_data(frame, image_column, label_column, person_column, use_boxes, validation_fraction, seed):
    required = [image_column, label_column, person_column] + (["x", "y", "w", "h"] if use_boxes else [])
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing training columns: {missing}")
    if frame[required].isna().any().any():
        raise ValueError("Training IDs, labels, person IDs and boxes must not be missing")
    frame = frame.copy()
    frame[label_column] = frame[label_column].astype(str).str.strip()
    unknown = set(frame[label_column]) - set(GESTURES)
    if unknown:
        raise ValueError(f"Unknown gesture labels: {sorted(unknown)}")
    if frame[image_column].duplicated().any():
        raise ValueError("Training image IDs must be unique")
    train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed).split(frame, groups=frame[person_column]))
    train, val = frame.iloc[train_idx].copy(), frame.iloc[val_idx].copy()
    if set(train[person_column]) & set(val[person_column]):
        raise AssertionError("Training and validation people overlap")
    return train, val


def check_classes(labels, where):
    missing = set(GESTURES) - set(labels)
    if missing:
        raise ValueError(f"{where} is missing classes: {sorted(missing)}; increase the sample size or change the split seed")


def make_model(c, gamma_factor, feature_count):
    if gamma_factor <= 0:
        raise ValueError("gamma_factor must be positive")
    gamma = "scale" if gamma_factor == 1.0 else gamma_factor / feature_count
    return make_pipeline(StandardScaler(), SVC(C=c, gamma=gamma, cache_size=512))


def experiment_specs(train_count, small_train, c_values):
    comparison_train = min(10000, train_count)
    experiments = [("baseline_pixels", "pixels", comparison_train, 1.0, 1.0),
                   ("hog_less_data", "hog", small_train, 5.0, 1.0)]
    experiments.extend((f"hog_c_{c:g}", "hog", comparison_train, c, 1.0) for c in c_values)
    experiments.append(("hog_wider_kernel", "hog", comparison_train, 5.0, 0.5))
    previous_train = min(20000, train_count)
    if previous_train > comparison_train:
        experiments.append(("hog_more_data", "hog", previous_train, 5.0, 1.0))
    larger_train = min(30000, train_count)
    if larger_train > previous_train:
        experiments.extend([
            ("hog_larger_c_5", "hog", larger_train, 5.0, 1.0),
            ("hog_larger_c_20", "hog", larger_train, 20.0, 1.0),
        ])
    medium_train = min(40000, train_count)
    if medium_train > larger_train:
        experiments.append(("hog_mid_c_20", "hog", medium_train, 20.0, 1.0))
    large_train = min(50000, train_count)
    if large_train > medium_train:
        experiments.append(("hog_largest_c_20", "hog", large_train, 20.0, 1.0))
    extra_train = min(60000, train_count)
    if extra_train > large_train:
        experiments.append(("hog_60000_c_20", "hog", extra_train, 20.0, 1.0))
    if train_count > extra_train:
        experiments.append(("hog_max_data_c_20", "hog", train_count, 20.0, 1.0))
    return experiments


def run_validation(frame, image_dir, image_column="image_id", label_column="sign", person_column="user_id",
                   use_boxes=True, validation_fraction=0.2, seed=42, max_train=65000,
                   small_train=2000, max_validation=3000, c_values=(1.0, 5.0, 20.0), crop_function=None):
    train, val = split_data(frame, image_column, label_column, person_column, use_boxes, validation_fraction, seed)
    train = sample_rows(train, max_train, seed)
    val = sample_rows(val, max_validation, seed + 1)
    small_train = min(small_train, len(train))
    if small_train <= 0:
        raise ValueError("small_train must be positive")
    if not c_values or any(c <= 0 for c in c_values):
        raise ValueError("c_values must contain positive values")
    comparison_train = min(10000, len(train))
    check_classes(train[label_column], "Training sample")
    check_classes(train.iloc[:small_train][label_column], "Small training sample")
    check_classes(train.iloc[:comparison_train][label_column], "Comparison training sample")
    check_classes(val[label_column], "Validation sample")
    print(f"People: train={train[person_column].nunique()}, validation={val[person_column].nunique()} (disjoint)")
    index = image_index(image_dir)
    x_train, _ = feature_matrices(train, index, image_column, use_boxes, crop_function=crop_function)
    x_val, feature_seconds = feature_matrices(val, index, image_column, use_boxes, crop_function=crop_function)
    y_train, y_val = train[label_column].to_numpy(), val[label_column].to_numpy()
    experiments = experiment_specs(len(train), small_train, c_values)
    results = []
    best_f1 = -1.0
    best_prediction = None
    for name, kind, n, c, gamma_factor in experiments:
        print(f"Training {name}: n={n}, C={c}, gamma_factor={gamma_factor}", flush=True)
        model = make_model(c, gamma_factor, x_train[kind].shape[1])
        start = time.perf_counter()
        model.fit(x_train[kind][:n], y_train[:n])
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predicted = model.predict(x_val[kind])
        prediction_seconds = time.perf_counter() - start
        results.append({"experiment": name, "features": kind, "train_images": n, "C": c,
                        "gamma_factor": gamma_factor,
                        "macro_f1": f1_score(y_val, predicted, labels=GESTURES, average="macro", zero_division=0),
                        "accuracy": accuracy_score(y_val, predicted), "fit_seconds": fit_seconds,
                        "predict_ms_per_image": prediction_seconds * 1000 / len(val),
                        "feature_and_predict_ms_per_image": (feature_seconds[kind] + prediction_seconds) * 1000 / len(val)})
        if results[-1]["macro_f1"] > best_f1:
            best_f1 = results[-1]["macro_f1"]
            best_prediction = predicted
    results = pd.DataFrame(results).sort_values("macro_f1", ascending=False, kind="stable").reset_index(drop=True)
    winner = results.iloc[0]
    predicted = best_prediction
    print(results.to_string(index=False))
    print("\nSelected model report (selection on this validation set is optimistic):")
    print(classification_report(y_val, predicted, labels=GESTURES, zero_division=0))
    print("Confusion matrix, rows=true and columns=predicted:")
    print(pd.DataFrame(confusion_matrix(y_val, predicted, labels=GESTURES), index=GESTURES, columns=GESTURES).to_string())
    predictions = pd.DataFrame({"image_id": val[image_column].to_numpy(), "true_label": y_val, "predicted_label": predicted})
    return results, predictions, winner.to_dict()


def read_sample(sample_path, sample_id_column="id", sample_label_column="label"):
    sample = pd.read_csv(sample_path, dtype={sample_id_column: str})
    if set(sample.columns) != {sample_id_column, sample_label_column}:
        raise ValueError(f"Expected exactly ID and label columns in sample submission; found {list(sample.columns)}. Configure their names.")
    if sample[sample_id_column].isna().any() or sample[sample_id_column].duplicated().any() or sample.empty:
        raise ValueError("Sample submission IDs must be nonempty and unique")
    if sample_id_column == sample_label_column:
        raise ValueError("ID and label columns must be different")
    return sample


def predict_with_saved_model(model_path, sample_path, test_dir, output_dir,
                             sample_id_column="id", sample_label_column="label"):
    sample = read_sample(sample_path, sample_id_column, sample_label_column)
    saved = joblib.load(model_path)
    test_features, _ = feature_matrices(sample, image_index(test_dir), sample_id_column, False, (saved["features"],))
    sample[sample_label_column] = saved["model"].predict(test_features[saved["features"]])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_dir / "submission.csv", index=False)
    print(f"Saved {len(sample)} predictions to {output_dir / 'submission.csv'}")
    return sample


def create_submission(frame, image_dir, sample_path, test_dir, output_dir, winner,
                      image_column="image_id", label_column="sign", person_column="user_id",
                      use_boxes=True, seed=42, sample_id_column="id", sample_label_column="label",
                      crop_function=None):
    sample = read_sample(sample_path, sample_id_column, sample_label_column)
    frame = frame.copy()
    frame[label_column] = frame[label_column].astype(str).str.strip()
    frame = sample_rows(frame, int(winner["train_images"]), seed)
    check_classes(frame[label_column], "Final training sample")
    index = image_index(image_dir)
    train_features, _ = feature_matrices(frame, index, image_column, use_boxes, (winner["features"],), crop_function)
    model = make_model(float(winner["C"]), float(winner["gamma_factor"]), train_features[winner["features"]].shape[1])
    model.fit(train_features[winner["features"]], frame[label_column].to_numpy())
    test_index = image_index(test_dir)
    test_features, _ = feature_matrices(sample, test_index, sample_id_column, False, (winner["features"],))
    sample[sample_label_column] = model.predict(test_features[winner["features"]])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_dir / "submission.csv", index=False)
    joblib.dump({"model": model, "features": winner["features"], "gestures": GESTURES}, output_dir / "track_b_model.joblib")
    print(f"Saved {len(sample)} predictions to {output_dir / 'submission.csv'}")
    return sample
