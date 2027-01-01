"""Run the trained models on a folder of images and write a submission CSV.

    python predict.py --track a --images <folder of photos> --output track_a_submission.csv
    python predict.py --track b --images <folder of 64x64 crops> --output track_b_submission.csv

Only load model files you trust: joblib files can run code.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRACK_A_MODELS = {
    "first": ROOT / "kaggle_5000" / "track_a_improved_model.joblib",
    "baseline": ROOT / "track_a_rescore_final.joblib",
    "cascade": ROOT / "track_a_cascade_final.joblib",
}
TRACK_B_MODEL = ROOT / "track_b_model.joblib"
EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

_models = None


def list_images(folder, sample):
    """(id, path) pairs, in the order of the sample submission when one is given."""
    paths = [p for p in sorted(Path(folder).rglob("*")) if p.suffix.lower() in EXTENSIONS]
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")
    index = {}
    for path in paths:
        if path.stem in index:
            raise ValueError(f"Two images share the ID {path.stem}")
        index[path.stem] = path
    if sample is None:
        return list(index.items())
    ids = pd.read_csv(sample, dtype={"id": str})["id"]
    missing = [name for name in ids if Path(name).stem not in index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} sample IDs have no image, e.g. {missing[0]}")
    return [(name, index[Path(name).stem]) for name in ids]


def load_track_a():
    global _models
    import track_a_cascade as cascade

    first = joblib.load(TRACK_A_MODELS["first"])
    _models = (cascade, first["vocabulary"], first["model"],
               joblib.load(TRACK_A_MODELS["baseline"]),
               cascade.read_models(TRACK_A_MODELS["cascade"]),
               joblib.load(TRACK_A_MODELS["cascade"])["choice"])
    cascade.configure_opencv()


def predict_box(item):
    name, path = item
    cascade, vocabulary, first_model, baseline, models, choice = _models
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    x1, y1, x2, y2 = map(float, cascade.predict(image, vocabulary, first_model, baseline, models, choice)[0])
    height, width = image.shape[:2]
    return {"id": name, "x": x1 / width, "y": y1 / height, "w": (x2 - x1) / width, "h": (y2 - y1) / height}


def run_track_a(items, output, workers):
    missing = [str(p) for p in TRACK_A_MODELS.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing model files: {missing}")
    # Finished rows are saved as they arrive, so a stopped run resumes.
    partial = output.with_suffix(".partial.csv")
    done = {}
    if partial.exists():
        done = {row["id"]: row for row in pd.read_csv(partial, dtype={"id": str}).to_dict("records")}
    pending = [item for item in items if item[0] not in done]
    print(f"{len(done)} already done, {len(pending)} to predict", flush=True)

    def save(results):
        for number, row in enumerate(results, 1):
            done[row["id"]] = row
            pd.DataFrame([row]).to_csv(partial, mode="a", header=not partial.exists(), index=False)
            if number % 25 == 0 or number == len(pending):
                print(f"Predicted {number}/{len(pending)}", flush=True)

    if pending and workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=load_track_a) as pool:
            save(pool.map(predict_box, pending))
    elif pending:
        load_track_a()
        save(map(predict_box, pending))
    pd.DataFrame([done[name] for name, _ in items], columns=["id", "x", "y", "w", "h"]).to_csv(output, index=False)
    partial.unlink(missing_ok=True)


def run_track_b(items, output, model_path):
    from track_b_workflow import features, read_gray

    if not model_path.exists():
        raise FileNotFoundError(f"Missing Track B model: {model_path}")
    saved = joblib.load(model_path)
    matrix = [features(read_gray(path), saved["features"]) for _, path in items]
    pd.DataFrame({"id": [name for name, _ in items], "label": saved["model"].predict(matrix)}).to_csv(
        output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--track", choices=("a", "b"), required=True)
    parser.add_argument("--images", type=Path, required=True, help="Folder of test images")
    parser.add_argument("--output", type=Path, required=True, help="CSV file to write")
    parser.add_argument("--sample", type=Path, help="sample_submission.csv, to keep its row order")
    parser.add_argument("--workers", type=int, default=1, help="Track A processes (more needs more memory)")
    parser.add_argument("--track-b-model", type=Path, default=TRACK_B_MODEL)
    args = parser.parse_args()
    items = list_images(args.images, args.sample)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.track == "a":
        run_track_a(items, args.output, args.workers)
    else:
        run_track_b(items, args.output, args.track_b_model)
    print(f"Wrote {len(items)} predictions to {args.output}")


if __name__ == "__main__":
    main()
