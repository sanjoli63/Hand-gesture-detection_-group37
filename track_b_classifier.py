"""Track B classical hand-gesture classifier.

Uses handcrafted HOG, local-binary-pattern, grayscale, and HSV features.
No neural networks, pretrained models, transfer learning, or external vision APIs.
"""

from __future__ import annotations

import argparse
import glob
import joblib
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from skimage.feature import local_binary_pattern


GESTURES = [
    "call", "dislike", "fist", "four", "grabbing", "grip", "one",
    "palm", "peace", "point", "rock", "stop", "three_gun",
    "thumb_index", "two_up",
]


def find_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    lowered = {str(column).lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    raise KeyError(
        f"Could not find any of {candidates}. Available columns: {list(frame.columns)}"
    )


def locate_track_b_data(explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser()
        if path.exists():
            return path
        raise FileNotFoundError(path)

    repo = Path(__file__).resolve().parent
    candidates = [
        repo / "track_b_data",
        Path.home() / ".cache" / "kagglehub" / "competitions"
        / "hand-gesture-recognition-competition-track-b",
    ]
    candidates.extend(repo.glob("*track*b*"))
    for candidate in candidates:
        if candidate.exists():
            csv_count = sum(1 for _ in candidate.rglob("*.csv"))
            if csv_count:
                return candidate
    raise FileNotFoundError(
        "Track B data not found. Pass --data-dir explicitly after downloading the competition."
    )


def load_frame(data_dir: Path, preferred_names: tuple[str, ...]) -> pd.DataFrame:
    csvs = list(data_dir.rglob("*.csv"))
    for preferred in preferred_names:
        for csv_path in csvs:
            if csv_path.stem.lower() == preferred:
                return pd.read_csv(csv_path)
    raise FileNotFoundError(
        f"Could not find {preferred_names} below {data_dir}"
    )


def build_image_index(image_dirs: list[Path]) -> dict[str, Path]:
    index: dict[str, Path] = {}
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    for image_dir in image_dirs:
        if not image_dir.exists():
            continue
        for pattern in extensions:
            for path in image_dir.rglob(pattern):
                index[path.stem] = path
                index[path.name] = path
    return index


def resolve_image(
    image_id: object,
    index: dict[str, Path],
    data_dir: Path,
) -> Path:
    value = str(image_id)
    candidates = (
        value,
        value.rsplit(".", 1)[0],
        Path(value).name,
        Path(value).stem,
    )
    for candidate in candidates:
        if candidate in index:
            return index[candidate]
    direct = data_dir / value
    if direct.is_file():
        return direct
    raise FileNotFoundError(f"Image not found for id {value}")


def extract_features(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)

    image = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    hog = cv2.HOGDescriptor(
        _winSize=(64, 64),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    ).compute(gray).ravel()

    lbp = local_binary_pattern(gray, P=8, R=1.0, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv_hist = cv2.calcHist(
        [hsv], [0, 1, 2], None, [8, 8, 8],
        [0, 180, 0, 256, 0, 256],
    ).ravel()
    hsv_hist /= hsv_hist.sum() + 1e-8

    edges = cv2.Canny(gray, 50, 150)
    edge_hist = cv2.resize(edges, (16, 16), interpolation=cv2.INTER_AREA).ravel()
    edge_hist = edge_hist.astype(np.float32) / 255.0

    grayscale_hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).ravel()
    grayscale_hist /= grayscale_hist.sum() + 1e-8

    return np.concatenate([hog, lbp_hist, hsv_hist, edge_hist, grayscale_hist]).astype(np.float32)


def extract_dataset(
    frame: pd.DataFrame,
    image_column: str,
    index: dict[str, Path],
    data_dir: Path,
    max_images: int | None,
) -> tuple[np.ndarray, list[str]]:
    rows = frame if max_images is None else frame.head(max_images)
    features: list[np.ndarray] = []
    found_ids: list[str] = []
    for index_row, image_id in enumerate(rows[image_column].tolist()):
        path = resolve_image(image_id, index, data_dir)
        features.append(extract_features(path))
        found_ids.append(str(image_id))
        if (index_row + 1) % 500 == 0:
            print(f"Extracted {index_row + 1}/{len(rows)} images", flush=True)
    return np.vstack(features), found_ids


def make_models() -> dict[str, object]:
    return {
        "rbf_svc": make_pipeline(
            StandardScaler(),
            SVC(C=5.0, gamma="scale", class_weight="balanced", probability=True),
        ),
        "linear_svc": make_pipeline(
            StandardScaler(),
            LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=5000),
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
    }


def soft_probability(model: object, features: np.ndarray) -> np.ndarray | None:
    if not hasattr(model, "predict_proba"):
        return None
    return model.predict_proba(features)


def align_probabilities(probabilities: np.ndarray, classes: np.ndarray, all_classes: np.ndarray) -> np.ndarray:
    aligned = np.zeros((len(probabilities), len(all_classes)), dtype=np.float64)
    for source_col, gesture in enumerate(classes):
        target_col = int(np.flatnonzero(all_classes == gesture)[0])
        aligned[:, target_col] = probabilities[:, source_col]
    return aligned


def person_split(frame: pd.DataFrame, train_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    user_column = None
    for candidate in ("user_id", "person_id", "subject_id"):
        lowered = {str(column).lower(): column for column in frame.columns}
        if candidate in lowered:
            user_column = lowered[candidate]
            break
    if user_column is None:
        raise KeyError("A person/user ID column is required for person-independent validation.")
    splitter = GroupShuffleSplit(n_splits=1, train_size=train_fraction, random_state=42)
    train_idx, val_idx = next(splitter.split(frame, groups=frame[user_column]))
    return train_idx, val_idx


def print_validation(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Macro-F1: {f1_score(y_true, y_pred, average='macro'):.4f}")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, labels=GESTURES, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred, labels=GESTURES))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--max-train-images", type=int, default=None)
    parser.add_argument("--max-test-images", type=int, default=None)
    parser.add_argument("--model-out", default="track_b_model.joblib")
    parser.add_argument("--output", default="track_b_submission.csv")
    args = parser.parse_args()

    data_dir = locate_track_b_data(args.data_dir)
    print(f"Track B data: {data_dir}")

    train = load_frame(data_dir, ("train", "train_crops", "training"))
    train_image_col = find_column(train, ("image_id", "id", "filename", "file_name"))
    label_col = find_column(train, ("gesture", "label", "sign", "class"))

    image_dirs = [path for path in data_dir.rglob("*") if path.is_dir()]
    image_index = build_image_index(image_dirs)
    print(f"Indexed {len(image_index) // 2} unique image files")

    train = train.copy()
    train[label_col] = train[label_col].astype(str).str.strip()

    if args.validation:
        train_idx, val_idx = person_split(train, args.train_fraction)
        train_frame = train.iloc[train_idx]
        val_frame = train.iloc[val_idx]
        if args.max_train_images:
            train_frame = train_frame.head(args.max_train_images)
        train_features, _ = extract_dataset(train_frame, train_image_col, image_index, data_dir, None)
        val_features, _ = extract_dataset(val_frame, train_image_col, image_index, data_dir, None)
        y_train = train_frame[label_col].to_numpy()
        y_val = val_frame[label_col].to_numpy()

        fitted: list[tuple[str, object, np.ndarray]] = []
        for name, model in make_models().items():
            print(f"Training {name}...", flush=True)
            model.fit(train_features, y_train)
            probabilities = soft_probability(model, val_features)
            if probabilities is not None:
                fitted.append((name, model, align_probabilities(probabilities, model.classes_, np.asarray(GESTURES))))
            joblib.dump(model, f"track_b_{name}.joblib")

        if fitted:
            ensemble = sum(item[2] for item in fitted) / len(fitted)
            y_pred = np.asarray(GESTURES)[ensemble.argmax(axis=1)]
        else:
            y_pred = fitted[0][1].predict(val_features)
        print_validation(y_val, y_pred)
        return 0

    train_frame = train
    if args.max_train_images:
        train_frame = train_frame.head(args.max_train_images)
    train_features, _ = extract_dataset(train_frame, train_image_col, image_index, data_dir, None)
    y_train = train_frame[label_col].to_numpy()

    fitted: list[tuple[str, object, np.ndarray]] = []
    try:
        test = load_frame(data_dir, ("test", "test_crops", "testing"))
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    test_image_col = find_column(test, ("image_id", "id", "filename", "file_name"))

    sample_submission = None
    for csv_path in data_dir.rglob("*.csv"):
        if "sample" in csv_path.stem.lower() and "submission" in csv_path.stem.lower():
            sample_submission = pd.read_csv(csv_path)
            break

    test_features, found_ids = extract_dataset(
        test, test_image_col, image_index, data_dir, args.max_test_images
    )
    test_ids = test[test_image_col].astype(str).tolist()[: len(found_ids)]

    all_probabilities: list[np.ndarray] = []
    for name, model in make_models().items():
        print(f"Training {name}...", flush=True)
        model.fit(train_features, y_train)
        joblib.dump(model, f"track_b_{name}.joblib")
        probabilities = soft_probability(model, test_features)
        if probabilities is not None:
            all_probabilities.append(
                align_probabilities(probabilities, model.classes_, np.asarray(GESTURES))
            )

    ensemble = sum(all_probabilities) / len(all_probabilities)
    predictions = np.asarray(GESTURES)[ensemble.argmax(axis=1)]

    if sample_submission is not None:
        id_col = find_column(sample_submission, ("id", "image_id"))
        label_sample_col = find_column(sample_submission, ("label", "gesture", "sign", "target"))
        submission = pd.DataFrame({
            id_col: test_ids,
            label_sample_col: predictions,
        })
    else:
        submission = pd.DataFrame({
            "id": test_ids,
            "label": predictions,
        })
    submission.to_csv(args.output, index=False)
    print(f"Saved {len(submission)} predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
