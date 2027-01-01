"""Extra evaluation numbers required for the presentation.

    python evaluation_report.py a --data <track_a_data> --results <cascade validation folder>
    python evaluation_report.py a-time --data <track_a_data> --results <cascade validation folder>
    python evaluation_report.py b --data <Track B data folder>

Track A `a` groups the saved validation IoUs by hand size, lighting and background.
`a-time` times the full detector on a few of those photos (one process).
Track B compares classifiers and reports the confusion matrix, per-class F1 and timing,
on the same person-disjoint split as the training notebook.
Results are written to `evaluation_results/`.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parent / "evaluation_results"


def validation_rows(results):
    rows = [json.loads(path.read_text(encoding="utf-8"))["row"] for path in sorted(Path(results).glob("*.json"))]
    if not rows:
        raise FileNotFoundError(f"No validation results in {results}")
    return pd.DataFrame(rows)


def photo_path(data, name):
    return data / "photos" / "train" / f"{name}.jpg"


def describe_photo(image, boxes):
    """Hand area share, mean brightness and background edge density of one photo."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = 512 / max(height, width)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 100, 200) > 0
    background = np.ones(edges.shape, bool)
    for x, y, w, h in boxes:
        background[int(y * edges.shape[0]):int(np.ceil((y + h) * edges.shape[0])),
                   int(x * edges.shape[1]):int(np.ceil((x + w) * edges.shape[1]))] = False
    return {"hand_size": max(w * h for _, _, w, h in boxes), "lighting": float(gray.mean()),
            "background": float(edges[background].mean())}


def score(frame):
    return {"photos": len(frame), "mean_iou": round(float(frame.iou.mean()), 3),
            "iou_50": round(float((frame.iou >= .5).mean()), 3),
            "iou_75": round(float((frame.iou >= .75).mean()), 3)}


def track_a(data, results):
    frame = validation_rows(results)
    table = pd.read_csv(data / "train.csv")
    truths = {name: group[["x", "y", "w", "h"]].to_numpy() for name, group in table.groupby("image_id")}
    details = [describe_photo(cv2.imread(str(photo_path(data, name))), truths[name]) for name in frame.id]
    frame = pd.concat([frame, pd.DataFrame(details)], axis=1)
    report = {"overall": score(frame)}
    for column, labels in (("hand_size", ("small", "medium", "large")),
                           ("lighting", ("dark", "medium", "bright")),
                           ("background", ("plain", "medium", "busy"))):
        groups = pd.qcut(frame[column], 3, labels=labels)
        report[column] = {label: dict(score(frame[groups == label]),
                                      low=float(frame[column][groups == label].min()),
                                      high=float(frame[column][groups == label].max()))
                          for label in labels}
    save("track_a_groups.json", report)


def time_track_a(data, results, count):
    import predict

    names = validation_rows(results).id.iloc[:count]
    started = time.perf_counter()
    predict.load_track_a()
    load_seconds = time.perf_counter() - started
    seconds = []
    for name in names:
        started = time.perf_counter()
        predict.predict_box((name, photo_path(data, name)))
        seconds.append(time.perf_counter() - started)
        print(f"{len(seconds)}/{count}: {seconds[-1]:.1f} s", flush=True)
    save("track_a_time.json", {"photos": count, "model_load_seconds": load_seconds,
                               "mean_seconds": float(np.mean(seconds)),
                               "median_seconds": float(np.median(seconds)),
                               "slowest_seconds": float(max(seconds))})


def classifiers():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC, LinearSVC

    return {
        "k-nearest neighbours": [KNeighborsClassifier(k, weights="distance", n_jobs=-1) for k in (3, 7)],
        "Random forest": [RandomForestClassifier(400, n_jobs=-1, random_state=42)],
        "Logistic regression": [LogisticRegression(C=c, max_iter=1000) for c in (.001, .1)],
        "Linear SVM": [LinearSVC(C=c, random_state=42) for c in (.0001, .01)],
        "RBF SVM": [SVC(C=c, cache_size=1000) for c in (5, 20)],
    }


def track_b(data):
    import joblib
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    import track_b_workflow as workflow

    names = workflow.GESTURES
    train, val = workflow.split_data(pd.read_csv(data / "train.csv"), "image_id", "sign", "user_id", True, .2, 42)
    train, val = workflow.sample_rows(train, 50000, 42), workflow.sample_rows(val, 3000, 43)
    index = workflow.image_index(data / "photos" / "train")
    make_crop = workflow.load_crop_recipe(data / "crop_recipe.py")
    (x_train, x_val) = (workflow.feature_matrices(part, index, "image_id", True, ("hog",), make_crop)[0]["hog"]
                        for part in (train, val))
    y_train, y_val = train.sign.to_numpy(), val.sign.to_numpy()

    def fit(model, count):
        pipeline = make_pipeline(StandardScaler(), model)
        started = time.perf_counter()
        pipeline.fit(x_train[:count], y_train[:count])
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        predicted = pipeline.predict(x_val)
        return pipeline, predicted, {
            "macro_f1": float(f1_score(y_val, predicted, average="macro")),
            "accuracy": float(accuracy_score(y_val, predicted)), "fit_seconds": fit_seconds,
            "predict_ms": (time.perf_counter() - started) * 1000 / len(y_val)}

    comparison = {}
    for family, models in classifiers().items():
        for model in models:
            values = fit(model, 10000)[2]
            print(family, model, values, flush=True)
            if values["macro_f1"] > comparison.get(family, {}).get("macro_f1", -1):
                comparison[family] = dict(values, settings=str(model))
        save("track_b_classifiers.json", comparison)

    from sklearn.svm import SVC
    pipeline, predicted, values = fit(SVC(C=20, cache_size=2000), len(y_train))
    per_class = f1_score(y_val, predicted, labels=names, average=None)
    OUTPUT.mkdir(exist_ok=True)
    pd.DataFrame(confusion_matrix(y_val, predicted, labels=names), index=names, columns=names).to_csv(
        OUTPUT / "track_b_confusion.csv")

    # Time one image at a time: read the crop, compute HOG, predict.
    saved = joblib.load(Path(__file__).resolve().parent / "track_b_model.joblib")
    crops = sorted((data / "test").rglob("*.*"))[:100]
    started = time.perf_counter()
    for path in crops:
        saved["model"].predict([workflow.features(workflow.read_gray(path), "hog")])
    single_ms = (time.perf_counter() - started) * 1000 / len(crops)
    save("track_b_final.json", dict(values, train_images=len(y_train), validation_images=len(y_val),
                                    single_image_ms=single_ms,
                                    per_class_f1=dict(zip(names, map(float, per_class)))))


def save(name, value):
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(f"Saved {OUTPUT / name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("a", "a-time", "b"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, help="Track A: folder of per-photo validation JSON files")
    parser.add_argument("--count", type=int, default=20, help="Photos to time for a-time")
    args = parser.parse_args()
    if args.task == "b":
        track_b(args.data)
    elif args.results is None:
        parser.error("--results is required for Track A")
    elif args.task == "a":
        track_a(args.data, args.results)
    else:
        time_track_a(args.data, args.results, args.count)


if __name__ == "__main__":
    main()
