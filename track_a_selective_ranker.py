"""Train and evaluate a separate selective-search hand-quality ranker."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from quality_ranking_experiment import boxes_and_quality
from track_a_detector import image_path
from track_a_proposal_oracle import (
    MAX_SIDE, REFERENCE, atomic_json, baseline_values, digest, selective_search_boxes, stable_hash,
)


SEED = 42
WORDS = 32
MAX_KEYPOINTS = 1000
DESCRIPTORS_PER_IMAGE = 160
SAMPLES_PER_GRADE = 16
MODEL_PARAMS = {"max_iter": 150, "max_leaf_nodes": 31, "learning_rate": .05,
                "min_samples_leaf": 20, "early_stopping": False, "random_state": SEED}


def image_key(image_id):
    return hashlib.sha256(image_id.encode()).hexdigest()


def resized_image(image):
    height, width = image.shape[:2]
    ratio = min(1., MAX_SIDE / max(height, width))
    if ratio == 1:
        return image
    return cv2.resize(image, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                      interpolation=cv2.INTER_AREA)


def sift_image(image):
    small = resized_image(image)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=MAX_KEYPOINTS).detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 128), dtype=np.float32)
    height, width = image.shape[:2]
    points = np.asarray([(point.pt[0] * width / small.shape[1], point.pt[1] * height / small.shape[0])
                         for point in keypoints], dtype=np.float32)
    return points, np.asarray(descriptors, dtype=np.float32)


def sampled_indices(quality, overlaps, image_id):
    rng_seed = int.from_bytes(hashlib.sha256(f"{SEED}:{image_id}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(rng_seed)
    bins = (np.flatnonzero(quality >= .5),
            np.flatnonzero((quality >= .1) & (quality < .5)),
            np.flatnonzero(~overlaps))
    selected = [rng.choice(indices, min(len(indices), SAMPLES_PER_GRADE), replace=False)
                for indices in bins]
    return np.concatenate(selected).astype(np.int32)


def proposal_features(image, boxes, points, words):
    height, width = image.shape[:2]
    small = resized_image(image)
    small_height, small_width = small.shape[:2]
    result = np.zeros((len(boxes), WORDS * 5 + 13), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        bw, bh = x2 - x1, y2 - y1
        inside = ((points[:, 0] >= x1) & (points[:, 0] < x2)
                  & (points[:, 1] >= y1) & (points[:, 1] < y2))
        selected_words = words[inside]
        if len(selected_words):
            local = points[inside]
            quadrants = ((local[:, 0] >= (x1 + x2) / 2).astype(np.int32)
                         + 2 * (local[:, 1] >= (y1 + y2) / 2).astype(np.int32))
            result[i, :WORDS] = np.bincount(selected_words, minlength=WORDS) / len(selected_words)
            for quadrant in range(4):
                cell = selected_words[quadrants == quadrant]
                if len(cell):
                    start = WORDS * (quadrant + 1)
                    result[i, start:start + WORDS] = np.bincount(cell, minlength=WORDS) / len(cell)
        sx1 = min(small_width - 1, max(0, int(x1 * small_width / width)))
        sy1 = min(small_height - 1, max(0, int(y1 * small_height / height)))
        sx2 = min(small_width, max(sx1 + 1, int(np.ceil(x2 * small_width / width))))
        sy2 = min(small_height, max(sy1 + 1, int(np.ceil(y2 * small_height / height))))
        patch = cv2.resize(small[sy1:sy2, sx1:sx2], (16, 16), interpolation=cv2.INTER_AREA)
        mean, std = cv2.meanStdDev(patch)
        result[i, WORDS * 5:] = [
            bw / width, bh / height, bw * bh / (width * height), bw / bh,
            (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            len(selected_words) / MAX_KEYPOINTS, *(mean.ravel() / 255), *(std.ravel() / 255),
        ]
    return result


def load_training_cache(path, key, image_id, image_hash):
    with np.load(path, allow_pickle=False) as saved:
        if (str(saved["key"]) != key or str(saved["image_id"]) != image_id
                or str(saved["image_hash"]) != image_hash):
            raise ValueError(f"Training checkpoint provenance mismatch: {path}")
        boxes, quality, points, descriptors = (
            saved[name] for name in ("boxes", "quality", "points", "descriptors"))
    if (boxes.ndim != 2 or boxes.shape[1:] != (4,) or quality.shape != (len(boxes),)
            or points.shape != (len(descriptors), 2) or descriptors.shape[1:] != (128,)
            or not all(np.isfinite(array).all() for array in (boxes, quality, points, descriptors))
            or np.any((quality < 0) | (quality > 1))
            or np.any(boxes[:, 2:] <= boxes[:, :2])):
        raise ValueError(f"Invalid training checkpoint: {path}")
    return boxes, quality, points, descriptors


def get_training_sample(image_id, group, image_file, image_hash, cache_dir, key):
    path = cache_dir / (image_key(image_id) + ".npz")
    if path.exists():
        return load_training_cache(path, key, image_id, image_hash), "cached"
    image = cv2.imread(str(image_file))
    if image is None:
        raise FileNotFoundError(f"Unreadable training image: {image_file}")
    boxes = np.asarray(selective_search_boxes(image), dtype=np.int32).reshape(-1, 4)
    if not len(boxes):
        raise ValueError(f"Selective search produced no training candidates: {image_id}")
    _, quality, overlap = boxes_and_quality(image, group, boxes)
    selected = sampled_indices(quality, overlap, image_id)
    points, descriptors = sift_image(image)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, key=key, image_id=image_id, image_hash=image_hash,
                            boxes=boxes[selected], quality=quality[selected].astype(np.float32),
                            points=points, descriptors=descriptors)
    temporary.replace(path)
    return load_training_cache(path, key, image_id, image_hash), "mined"


def load_model(path, signature, training_ids):
    artifact = joblib.load(path)
    if (not isinstance(artifact, dict) or artifact.get("signature") != signature
            or artifact.get("training_ids") != training_ids
            or not isinstance(artifact.get("vocabulary"), MiniBatchKMeans)
            or not isinstance(artifact.get("ranker"), HistGradientBoostingRegressor)):
        raise ValueError(f"Incompatible selective-search ranker: {path}")
    if not hasattr(artifact["vocabulary"], "cluster_centers_") or not hasattr(artifact["ranker"], "n_features_in_"):
        raise ValueError(f"Unfitted selective-search ranker: {path}")
    return artifact


def report_metrics(rows, method):
    selected = [row for row in rows if row["method"] == method]
    iou = np.asarray([row["iou"] for row in selected])
    oracle = np.asarray([row["oracle_iou"] for row in selected])
    return {"images": len(selected), "mean_iou": float(iou.mean()),
            "iou_ge_0_50": float((iou >= .5).mean()), "iou_ge_0_75": float((iou >= .75).mean()),
            "candidate_recall_0_50": float((oracle >= .5).mean()),
            "candidate_recall_0_75": float((oracle >= .75).mean()),
            "mean_candidate_best_iou": float(oracle.mean()),
            "no_hand_overlap": float(np.mean([not row["overlaps_hand"] for row in selected])),
            "mean_seconds_per_image": float(np.mean([row["seconds"] for row in selected]))}


def save_overlay(image, truths, selected, baseline, path):
    panels = []
    for label, box in (("selective ranker", selected), ("previous quality model", baseline)):
        panel = image.copy()
        for truth in truths:
            cv2.rectangle(panel, tuple(map(int, truth[:2])), tuple(map(int, truth[2:])), (0, 255, 0), 2)
        cv2.rectangle(panel, tuple(map(int, box[:2])), tuple(map(int, box[2:])), (0, 0, 255), 2)
        cv2.putText(panel, label + ": green truth, red prediction", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2)
        panels.append(panel)
    if not cv2.imwrite(str(path), np.hstack(panels)):
        raise OSError(f"Could not write validation overlay: {path}")


def run_selective_ranker(training_ids, validation_ids, mapping, groups, annotations, images, root):
    if not hasattr(cv2, "SIFT_create") or not hasattr(cv2, "ximgproc") or not hasattr(cv2.ximgproc, "segmentation"):
        raise RuntimeError("This experiment requires OpenCV SIFT and ximgproc selective search")
    if len(validation_ids) != 400 or len(set(validation_ids)) != 400:
        raise ValueError("This comparison requires 400 distinct held-out validation images")
    if not training_ids or len(set(training_ids)) != len(training_ids):
        raise ValueError("Training images must be nonempty and unique")
    if set(mapping.loc[training_ids]) & set(mapping.loc[validation_ids]):
        raise ValueError("Training and validation people overlap")
    cv2.setNumThreads(1)
    cv2.setUseOptimized(False)
    if cv2.useOptimized():
        raise RuntimeError("Could not disable the OpenCV optimized backend")
    root, images = Path(root), Path(images)
    reference = root / "xgb_experiments" / REFERENCE
    reference_settings = json.loads((reference / "settings.json").read_text(encoding="utf-8"))
    if stable_hash(reference_settings) != REFERENCE or reference_settings["validation_ids"] != validation_ids:
        raise ValueError("Reference settings or validation IDs do not match")
    old_dir = root / "experiments" / reference_settings["reference"]
    old = json.loads((old_dir / "settings.json").read_text(encoding="utf-8"))
    if (stable_hash(old) != reference_settings["reference"] or digest(annotations) != old["annotations"]
            or old["validation"] != validation_ids
            or digest(old_dir / "experimental_models.joblib") != reference_settings["reference_model"]):
        raise ValueError("Reference annotations, settings or model do not match")
    baseline_model_hash = digest(reference / "xgb_ranker.joblib")
    sources = {name: digest(Path(__file__).with_name(name)) for name in
               ("track_a_selective_ranker.py", "track_a_proposal_oracle.py", "track_a_proposal_benchmark.py",
                "quality_ranking_experiment.py", "track_a_detector.py")}
    extraction = {"source": sources, "annotations": digest(annotations), "opencv": cv2.__version__,
                  "opencv_build": hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
                  "numpy": np.__version__, "pandas": pd.__version__, "max_side": MAX_SIDE,
                  "seed": SEED, "keypoints": MAX_KEYPOINTS,
                  "samples_per_grade": SAMPLES_PER_GRADE, "opencv_optimized": cv2.useOptimized()}
    cache_key = stable_hash(extraction)
    image_hashes = {name: digest(image_path(images, name)) for name in training_ids + validation_ids}
    for name in validation_ids:
        if (reference_settings["validation_images"].get(name) != image_hashes[name]
                or old["images"].get(name) != image_hashes[name]):
            raise ValueError(f"Validation image has changed: {name}")
    config = {"extraction": cache_key, "training_ids": training_ids, "validation_ids": validation_ids,
              "image_hashes": image_hashes, "reference": REFERENCE, "baseline_model": baseline_model_hash,
              "sklearn": sklearn.__version__, "joblib": joblib.__version__, "vocabulary_words": WORDS,
              "descriptors_per_image": DESCRIPTORS_PER_IMAGE, "model_params": MODEL_PARAMS}
    signature = stable_hash(config)
    output = root / "selective_ranker_experiments" / signature
    cache_dir = root / "selective_training_cache" / cache_key
    output.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "settings.json", config)
    print("Selective ranker output:", output, flush=True)
    print("Training-image cache:", cache_dir, flush=True)
    model_path = output / "selective_ranker.joblib"
    temporary_model = model_path.with_name(model_path.name + ".tmp")
    ready_marker = model_path.with_name(model_path.name + ".tmp.ready.json")
    with threadpool_limits(limits=1):
        if model_path.exists():
            artifact = load_model(model_path, signature, training_ids)
            print("Reusing trained selective-search ranker", flush=True)
        elif temporary_model.exists() and ready_marker.exists():
            saved_marker = json.loads(ready_marker.read_text(encoding="utf-8"))
            if saved_marker != {"signature": signature, "model_hash": digest(temporary_model)}:
                raise ValueError(f"Interrupted model save does not match its marker: {temporary_model}")
            artifact = load_model(temporary_model, signature, training_ids)
            temporary_model.rename(model_path)
            print("Recovered trained selective-search ranker", flush=True)
        else:
            if temporary_model.exists():
                print("Incomplete model save; retraining from cached training images", flush=True)
            elif ready_marker.exists():
                raise FileNotFoundError(f"Model save marker exists without its model: {ready_marker}")
            target_parts, descriptors_for_vocabulary = [], []
            counts = {"cached": 0, "mined": 0}
            for number, name in enumerate(training_ids, 1):
                path = image_path(images, name)
                if digest(path) != image_hashes[name]:
                    raise ValueError(f"Training image changed during run: {name}")
                if not (cache_dir / (image_key(name) + ".npz")).exists():
                    print(f"Mining training image {number}/{len(training_ids)}: {name}", flush=True)
                sample, origin = get_training_sample(name, groups[name], path, image_hashes[name], cache_dir, cache_key)
                counts[origin] += 1
                target_parts.append(sample[1])
                descriptors = sample[3]
                rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"vocab:{SEED}:{name}".encode()).digest()[:8], "big"))
                if len(descriptors):
                    indices = rng.choice(len(descriptors), min(len(descriptors), DESCRIPTORS_PER_IMAGE), replace=False)
                    descriptors_for_vocabulary.append(descriptors[indices])
                if number % 25 == 0 or number == len(training_ids):
                    print(f"Training proposals {number}/{len(training_ids)}: {counts}", flush=True)
            if not descriptors_for_vocabulary or sum(len(part) for part in descriptors_for_vocabulary) < WORDS:
                raise ValueError("Not enough training SIFT descriptors to build the vocabulary")
            targets = np.concatenate(target_parts)
            if not (np.any(targets >= .5) and np.any((targets >= .1) & (targets < .5)) and np.any(targets == 0)):
                raise ValueError("Training samples require positive, medium-quality, and non-overlapping candidates")
            print("Fitting SIFT vocabulary from training people only", flush=True)
            vocabulary = MiniBatchKMeans(n_clusters=WORDS, random_state=SEED, n_init=3, batch_size=4096)
            vocabulary.fit(np.concatenate(descriptors_for_vocabulary))
            del descriptors_for_vocabulary
            matrices = []
            for number, name in enumerate(training_ids, 1):
                boxes, _, points, descriptors = load_training_cache(
                    cache_dir / (image_key(name) + ".npz"), cache_key, name, image_hashes[name])
                image = cv2.imread(str(image_path(images, name)))
                if image is None or digest(image_path(images, name)) != image_hashes[name]:
                    raise ValueError(f"Training image missing or changed: {name}")
                word_ids = vocabulary.predict(descriptors) if len(descriptors) else np.empty(0, dtype=np.int32)
                matrices.append(proposal_features(image, boxes, points, word_ids))
                if number % 25 == 0 or number == len(training_ids):
                    print(f"Training features {number}/{len(training_ids)}", flush=True)
            print(f"Training quality ranker on {len(targets)} candidates", flush=True)
            ranker = HistGradientBoostingRegressor(**MODEL_PARAMS)
            ranker.fit(np.concatenate(matrices), targets)
            artifact = {"signature": signature, "training_ids": training_ids,
                        "vocabulary": vocabulary, "ranker": ranker}
            joblib.dump(artifact, temporary_model)
            atomic_json(ready_marker, {"signature": signature, "model_hash": digest(temporary_model)})
            temporary_model.replace(model_path)
        model_hash = digest(model_path)
        validation_dir = output / "validation_cache"
        overlay_dir = output / "overlays"
        validation_dir.mkdir(exist_ok=True)
        overlay_dir.mkdir(exist_ok=True)
        rows = []
        for number, name in enumerate(validation_ids, 1):
            checkpoint_name = image_key(name) + ".json"
            baseline = json.loads((reference / "validation_cache" / checkpoint_name).read_text(encoding="utf-8"))
            baseline_values(baseline, name, image_hashes[name], REFERENCE, baseline_model_hash, str(mapping.loc[name]))
            path = validation_dir / checkpoint_name
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if (saved.get("signature") != signature or saved.get("model_hash") != model_hash
                        or saved.get("image_hash") != image_hashes[name]):
                    raise ValueError(f"Validation checkpoint mismatch: {name}")
                result = saved["rows"]
            else:
                image_file = image_path(images, name)
                if digest(image_file) != image_hashes[name]:
                    raise ValueError(f"Validation image changed during run: {name}")
                image = cv2.imread(str(image_file))
                if image is None:
                    raise FileNotFoundError(f"Unreadable validation image: {image_file}")
                print(f"Processing validation image {number}/400: {name}", flush=True)
                started = time.perf_counter()
                boxes = np.asarray(selective_search_boxes(image), dtype=np.int32).reshape(-1, 4)
                if not len(boxes):
                    raise ValueError(f"Selective search produced no validation candidates: {name}")
                points, descriptors = sift_image(image)
                words = artifact["vocabulary"].predict(descriptors) if len(descriptors) else np.empty(0, dtype=np.int32)
                features = proposal_features(image, boxes, points, words)
                predictions = np.asarray(artifact["ranker"].predict(features))
                if predictions.shape != (len(boxes),) or not np.isfinite(predictions).all():
                    raise ValueError(f"Invalid ranking predictions: {name}")
                chosen = int(np.argmax(predictions))
                elapsed = time.perf_counter() - started
                truths, quality, overlap = boxes_and_quality(image, groups[name], boxes)
                current = {"id": name, "user_id": str(mapping.loc[name]), "method": "selective_sift_quality",
                           "iou": float(quality[chosen]), "oracle_iou": float(quality.max()),
                           "overlaps_hand": bool(overlap[chosen]), "seconds": elapsed,
                           "box": boxes[chosen].tolist(), "candidate_count": len(boxes)}
                old_row = next(row for row in baseline["rows"] if row["method"] == "quality_hist_gradient_combined")
                prior = {"id": name, "user_id": str(mapping.loc[name]), "method": "previous_quality_combined",
                         "iou": old_row["iou"], "oracle_iou": old_row["top_oracle_iou"],
                         "overlaps_hand": old_row["overlaps_hand"], "seconds": old_row["seconds"],
                         "box": [old_row[key] for key in ("x1", "y1", "x2", "y2")]}
                if number <= 20:
                    save_overlay(image, truths, current["box"], prior["box"], overlay_dir / f"{number:03d}_{image_key(name)}.jpg")
                result = [current, prior]
                atomic_json(path, {"signature": signature, "model_hash": model_hash,
                                   "image_hash": image_hashes[name], "rows": result})
                print(f"Validated {number}/400: {name}", flush=True)
            if (len(result) != 2 or {row["method"] for row in result} != {"selective_sift_quality", "previous_quality_combined"}
                    or any(row["id"] != name or row["user_id"] != str(mapping.loc[name]) for row in result)):
                raise ValueError(f"Invalid validation rows: {name}")
            rows.extend(result)
    frame = pd.DataFrame(rows)
    temporary_predictions = output / "predictions.csv.tmp"
    frame.to_csv(temporary_predictions, index=False)
    temporary_predictions.replace(output / "predictions.csv")
    report = {"signature": signature, "development_set": True, "training_images": len(training_ids),
              "baseline_training_images": len(old["train"]), "validation_images": len(validation_ids),
              "metrics": {method: report_metrics(rows, method) for method in
                          ("previous_quality_combined", "selective_sift_quality")},
              "face_false_positives": "Unavailable without face annotations; no-hand-overlap is only a proxy.",
              "timing_note": "New-method timing includes proposal generation, SIFT, features and ranking; baseline timing is from the earlier run.",
              "deployment": "No model is automatically deployed; confirm any improvement on additional unseen people."}
    atomic_json(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
