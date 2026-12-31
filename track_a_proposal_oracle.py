"""Compare classical proposals with the saved 400-image development baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from quality_ranking_experiment import boxes_and_quality
from track_a_detector import DEFAULT_DATA_ROOT, image_path
from track_a_proposal_benchmark import contour_boxes


REFERENCE = "33b0a06bceb765169aabbce5a70eb94c83e9fd8d94f8d62636949e0492435733"
METHODS = ("edge_contours", "colour_contours", "selective_search_fast")
MAX_SIDE = 640


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def selective_search_boxes(image):
    height, width = image.shape[:2]
    ratio = min(1.0, MAX_SIDE / max(height, width))
    if ratio < 1:
        resized = cv2.resize(image, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                             interpolation=cv2.INTER_AREA)
    else:
        resized = image
    small_height, small_width = resized.shape[:2]
    search = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    search.setBaseImage(resized)
    search.switchToSelectiveSearchFast()
    boxes = []
    for x, y, w, h in search.process():
        x1 = max(0, min(width, int(x * width / small_width)))
        y1 = max(0, min(height, int(y * height / small_height)))
        x2 = max(0, min(width, int((x + w) * width / small_width)))
        y2 = max(0, min(height, int((y + h) * height / small_height)))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def best_quality(image, group, boxes):
    if not len(boxes):
        return 0.0
    _, quality, _ = boxes_and_quality(image, group, np.asarray(boxes, dtype=np.int32))
    return float(quality.max())


def baseline_values(checkpoint, image_id, image_hash, signature, model_hash, user_id):
    if (checkpoint.get("signature") != signature or checkpoint.get("image_hash") != image_hash
            or checkpoint.get("model_hash") != model_hash):
        raise ValueError(f"Baseline checkpoint provenance mismatch: {image_id}")
    rows = checkpoint["rows"]
    expected = {"svm", "quality_hist_gradient_combined", "xgb_pairwise"}
    if (len(rows) != len(expected) or {row["method"] for row in rows} != expected
            or any(row["id"] != image_id or row["user_id"] != user_id for row in rows)):
        raise ValueError(f"Invalid baseline checkpoint: {image_id}")
    values = [(row["full_oracle_iou"], row["top_oracle_iou"]) for row in rows]
    if (any(pair != values[0] for pair in values)
            or not all(np.isfinite(v) and 0 <= v <= 1 for v in values[0])):
        raise ValueError(f"Invalid baseline oracle values: {image_id}")
    return values[0]


def summarize(rows, total):
    result = {}
    if not rows:
        return {"completed_images": 0, "required_images": total, "metrics": result}
    for method in ("top_100_svm", "full_svm", *METHODS,
                   "top_100_plus_classical", "full_svm_plus_classical"):
        scores = np.asarray([row["best_iou"][method] for row in rows])
        entry = {
            "images": len(rows),
            "mean_best_iou": float(scores.mean()),
            "recall_0_50": float((scores >= .5).mean()),
            "recall_0_75": float((scores >= .75).mean()),
        }
        if method in METHODS:
            entry["mean_candidates"] = float(np.mean([row["counts"][method] for row in rows]))
            entry["mean_seconds"] = float(np.mean([row["seconds"][method] for row in rows]))
        result[method] = entry
    baseline = np.asarray([row["best_iou"]["full_svm"] for row in rows])
    combined = np.asarray([row["best_iou"]["full_svm_plus_classical"] for row in rows])
    return {
        "completed_images": len(rows), "required_images": total,
        "development_set": True, "metrics": result,
        "full_union_improves_fraction": float((combined > baseline + 1e-12).mean()),
        "interpretation": "Oracle IoU uses ground truth to choose boxes; it is not a detector score.",
        "candidate_counts": "Individual new methods only; union boxes can include duplicates.",
        "selective_search_max_image_side": MAX_SIDE,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("track_a_chunks_sklearn172_auto"))
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--batch-size", type=int, default=400,
                        help="Maximum new images to process before stopping; rerun to resume")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not hasattr(cv2, "ximgproc") or not hasattr(cv2.ximgproc, "segmentation"):
        raise RuntimeError("Selective search requires opencv-contrib-python with ximgproc")
    cv2.setNumThreads(1)
    cv2.setUseOptimized(False)
    if cv2.useOptimized():
        raise RuntimeError("Could not disable the OpenCV optimized backend")

    reference = args.root / "xgb_experiments" / REFERENCE
    settings = json.loads((reference / "settings.json").read_text(encoding="utf-8"))
    if stable_hash(settings) != REFERENCE:
        raise ValueError("XGBoost reference settings do not match their signature")
    previous_dir = args.root / "experiments" / settings["reference"]
    previous = json.loads((previous_dir / "settings.json").read_text(encoding="utf-8"))
    if (stable_hash(previous) != settings["reference"]
            or digest(args.annotations) != previous["annotations"]
            or digest(previous_dir / "experimental_models.joblib") != settings["reference_model"]):
        raise ValueError("Reference settings, annotations or baseline model have changed")
    ids = settings["validation_ids"]
    if len(ids) != 400 or len(set(ids)) != 400 or ids != previous["validation"]:
        raise ValueError("Expected the identical 400-image validation manifest")
    table = pd.read_csv(args.annotations, dtype={"image_id": str, "user_id": str})
    if table[["image_id", "user_id", "x", "y", "w", "h"]].isna().any().any():
        raise ValueError("Annotations contain missing IDs or boxes")
    if (table.groupby("image_id").user_id.nunique() != 1).any():
        raise ValueError("An image belongs to more than one person")
    mapping = table.drop_duplicates("image_id").set_index("image_id").user_id
    if not (set(ids) | set(previous["train"]) | set(settings["training_ids"])).issubset(mapping.index):
        raise ValueError("Saved training or validation images are missing from annotations")
    validation_people = set(mapping.loc[ids])
    training_people = set(mapping.loc[previous["train"]]) | set(mapping.loc[settings["training_ids"]])
    if validation_people & training_people:
        raise ValueError("Training and validation people overlap")
    groups = {name: group for name, group in table[table.image_id.isin(ids)].groupby("image_id", sort=False)}
    model_hash = digest(reference / "xgb_ranker.joblib")
    config = {"reference": REFERENCE,
              "source": {name: digest(Path(__file__).with_name(name)) for name in
                         ("track_a_proposal_oracle.py", "track_a_proposal_benchmark.py",
                          "quality_ranking_experiment.py", "track_a_detector.py")},
              "opencv": cv2.__version__, "opencv_build": hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
              "numpy": np.__version__, "pandas": pd.__version__, "max_side": MAX_SIDE,
              "opencv_optimized": cv2.useOptimized(), "methods": list(METHODS)}
    signature = stable_hash(config)
    output = args.root / "proposal_oracle" / signature
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "settings.json", config)
    checkpoints = output / "validation_cache"
    checkpoints.mkdir(exist_ok=True)
    print("Proposal oracle output:", output, flush=True)
    rows = []
    processed = 0
    for image_id in ids:
        image_file = image_path(args.images, image_id)
        if not image_file.is_file():
            raise FileNotFoundError(f"Missing validation image: {image_file}")
        image_hash = digest(image_file)
        if (settings["validation_images"].get(image_id) != image_hash
                or previous["images"].get(image_id) != image_hash):
            raise ValueError(f"Validation image has changed: {image_id}")
        name = hashlib.sha256(image_id.encode()).hexdigest() + ".json"
        baseline_path = reference / "validation_cache" / name
        checkpoint = json.loads(baseline_path.read_text(encoding="utf-8"))
        full, top = baseline_values(checkpoint, image_id, image_hash, REFERENCE, model_hash,
                                    str(mapping.loc[image_id]))
        output_path = checkpoints / name
        if output_path.exists():
            row = json.loads(output_path.read_text(encoding="utf-8"))
            if (row.get("signature") != signature or row.get("image_id") != image_id
                    or row.get("image_hash") != image_hash
                    or row["best_iou"]["full_svm"] != full or row["best_iou"]["top_100_svm"] != top):
                raise ValueError(f"Proposal checkpoint mismatch: {image_id}")
        elif processed < args.batch_size:
            image = cv2.imread(str(image_file))
            if image is None:
                raise ValueError(f"Unreadable validation image: {image_file}")
            scores = {"top_100_svm": top, "full_svm": full}
            counts, seconds = {}, {}
            for method in METHODS:
                started = time.perf_counter()
                if method == "selective_search_fast":
                    boxes = selective_search_boxes(image)
                else:
                    boxes = contour_boxes(image, "edge" if method == "edge_contours" else "colour")
                seconds[method] = time.perf_counter() - started
                counts[method] = len(boxes)
                scores[method] = best_quality(image, groups[image_id], boxes)
            new_best = max(scores[method] for method in METHODS)
            scores["top_100_plus_classical"] = max(top, new_best)
            scores["full_svm_plus_classical"] = max(full, new_best)
            row = {"signature": signature, "image_id": image_id, "image_hash": image_hash,
                   "user_id": str(mapping.loc[image_id]), "best_iou": scores,
                   "counts": counts, "seconds": seconds}
            atomic_json(output_path, row)
            processed += 1
            print(f"Processed {processed}/{args.batch_size} new images: {image_id}", flush=True)
        else:
            continue
        rows.append(row)
    report = summarize(rows, len(ids))
    report["signature"] = signature
    atomic_json(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
