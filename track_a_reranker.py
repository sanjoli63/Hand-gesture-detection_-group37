"""Second-stage re-ranker over the best boxes of the `ranker_v2` regressor.

Run `track_a_reranker.ipynb` (train, then validate). Both steps resume if rerun.
The `ranker_v2` cache and model are only read, never changed.
"""
from __future__ import annotations

import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from quality_ranking_experiment import boxes_and_quality
from track_a_detector import image_path
from track_a_proposal_oracle import atomic_json, digest, selective_search_boxes, stable_hash
from track_a_ranker_v2 import (
    cache_file, configure_opencv, features_for, load_cached, load_context, model_directory,
    person_bootstrap, sample_grades, split_by_person,
)
from track_a_selective_ranker import (
    MODEL_PARAMS, SEED, image_key, proposal_features, report_metrics, save_overlay, sift_image,
)


FIRST_STAGE = "regressor_48_per_grade"
TOP_N = 50
DEDUPE_IOU = .8
FOLDS = 3
CROP = 48
SECOND_PARAMS = {"max_iter": 300, "max_leaf_nodes": 31, "learning_rate": .05,
                 "min_samples_leaf": 50, "l2_regularization": 1., "max_features": .3,
                 "early_stopping": False, "random_state": SEED}
# Share of the second-stage score, and how many boxes may be blended into the winner.
BLENDS = (0., .25, .5, .75, 1.)
FUSE_COUNTS = (1, 3, 5, 10)
FUSE_IOU = .5


def iou_to(box, boxes):
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=1)
    union = np.prod(box[2:] - box[:2]) + np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) - intersection
    return intersection / union


def top_candidates(boxes, scores, count=TOP_N):
    """Best-scoring boxes, skipping near-duplicates of a better one."""
    order = np.argsort(-scores, kind="stable")
    kept = []
    while len(order) and len(kept) < count:
        kept.append(order[0])
        order = order[1:][iou_to(boxes[order[0]], boxes[order[1:]]) < DEDUPE_IOU]
    return np.asarray(kept, dtype=np.int64)


def final_box(boxes, first, second, blend, fuse):
    """Pick the best blended score, then average it with strong overlapping boxes."""
    scores = (1 - blend) * first + blend * second
    order = np.argsort(-scores, kind="stable")
    best = boxes[order[0]].astype(np.float64)
    chosen = order[:fuse]
    chosen = chosen[iou_to(boxes[order[0]], boxes[chosen]) >= FUSE_IOU]
    if len(chosen) < 2:
        return best
    # Sharp weights: boxes scoring clearly below the winner barely move it.
    weights = np.exp((scores[chosen] - scores[order[0]]) / .05)
    return (boxes[chosen] * weights[:, None]).sum(axis=0) / weights.sum()


def colour_histograms(hsv, ycrcb):
    pixels = hsv.shape[0] * hsv.shape[1]
    parts = [cv2.calcHist([ycrcb], [1, 2], None, [8, 8], [0, 256, 0, 256]).ravel(),
             cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel(),
             cv2.calcHist([hsv], [1], None, [8], [0, 256]).ravel(),
             cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()]
    return np.concatenate(parts) / pixels


def skin_mask(ycrcb):
    return cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127)) > 0


def crop_features(image, box):
    """HOG, colour, skin, edge and surrounding-area description of one box."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    mx, my = round((x2 - x1) * .1), round((y2 - y1) * .1)
    tight = image[max(0, y1 - my):min(height, y2 + my), max(0, x1 - mx):min(width, x2 + mx)]
    crop = cv2.resize(tight, (CROP, CROP), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    shape = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                block_norm="L2-Hys", transform_sqrt=True)
    hsv, ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    skin = skin_mask(ycrcb)
    skin_grid = skin.astype(np.float32).reshape(6, CROP // 6, 6, CROP // 6).mean(axis=(1, 3)).ravel()

    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    wx1, wy1 = max(0, int(cx - (x2 - x1))), max(0, int(cy - (y2 - y1)))
    wx2, wy2 = min(width, int(np.ceil(cx + (x2 - x1)))), min(height, int(np.ceil(cy + (y2 - y1))))
    around = cv2.resize(image[wy1:wy2, wx1:wx2], (CROP, CROP), interpolation=cv2.INTER_AREA)
    around_hsv = cv2.cvtColor(around, cv2.COLOR_BGR2HSV)
    around_ycrcb = cv2.cvtColor(around, cv2.COLOR_BGR2YCrCb)
    around_colour = colour_histograms(around_hsv, around_ycrcb)
    around_skin = skin_mask(around_ycrcb).astype(np.float32)
    around_grid = around_skin.reshape(4, CROP // 4, 4, CROP // 4).mean(axis=(1, 3)).ravel()

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy)
    border = np.concatenate([magnitude[:4].ravel(), magnitude[-4:].ravel(),
                             magnitude[4:-4, :4].ravel(), magnitude[4:-4, -4:].ravel()])
    edges = [magnitude.mean() / 255, magnitude.std() / 255, (magnitude > 40).mean(),
             magnitude[12:36, 12:36].mean() / 255, border.mean() / 255]

    colour = colour_histograms(hsv, ycrcb)
    skin_stats = [skin.mean(), skin[12:36, 12:36].mean(), skin.mean() - around_skin.mean()]
    return np.concatenate([shape, colour, colour - around_colour, skin_grid, around_grid,
                           skin_stats, edges]).astype(np.float32)


def candidate_features(image, boxes, first_features, scores, indices):
    """Second-stage rows for the chosen boxes: new crop features plus first-stage evidence."""
    best = scores[indices[0]]
    rows = [np.concatenate([crop_features(image, boxes[i]), first_features[i],
                            [scores[i], scores[i] - best, rank / TOP_N]])
            for rank, i in enumerate(indices)]
    return np.asarray(rows, dtype=np.float32)


_LOADED = {}


def training_job(image_id, image_file, cache_dir, cache_key, model_path, path):
    configure_opencv()
    if model_path not in _LOADED:
        _LOADED[model_path] = joblib.load(model_path)
    vocabulary, model = _LOADED[model_path]
    context = {"cache_key": cache_key, "images": image_file.parent}
    with threadpool_limits(limits=1):
        first, _ = features_for(context, cache_dir, image_id, vocabulary)
        sample = load_cached(cache_file(cache_dir, image_id), cache_key, image_id)
        boxes = sample["boxes"]
        scores = model.predict(first)
        indices = top_candidates(boxes, scores)
        image = cv2.imread(str(image_file))
        features = candidate_features(image, boxes, first, scores, indices)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, features=features, boxes=boxes[indices],
                            quality=sample["quality"][indices], first=scores[indices].astype(np.float32),
                            best_any=float(sample["quality"].max()))
    temporary.replace(path)


def person_folds(image_ids, people, folds=FOLDS):
    names = sorted(set(people[name] for name in image_ids))
    random.Random(SEED).shuffle(names)
    fold_of = {person: number % folds for number, person in enumerate(names)}
    return {name: fold_of[people[name]] for name in image_ids}


def fit_fold_models(context, cache_dir, output, vocabulary, folds):
    """First-stage copies that never saw the images they will propose boxes for."""
    paths = [output / f"first_fold{number}.joblib" for number in range(FOLDS)]
    if all(path.exists() for path in paths):
        return paths
    matrices, targets, owners = [], [], []
    ids = context["training_ids"]
    for number, name in enumerate(ids, 1):
        sample = load_cached(cache_file(cache_dir, name), context["cache_key"], name)
        chosen = sample_grades(sample["quality"], sample["overlaps"], name, (48,))[48]
        features, quality = features_for(context, cache_dir, name, vocabulary, chosen)
        matrices.append(features)
        targets.append(quality)
        owners.append(np.full(len(quality), folds[name]))
        if number % 200 == 0 or number == len(ids):
            print(f"First-stage features {number}/{len(ids)}", flush=True)
    matrix, target, owner = np.concatenate(matrices), np.concatenate(targets), np.concatenate(owners)
    del matrices
    for number, path in enumerate(paths):
        print(f"Fitting first-stage fold {number + 1}/{FOLDS}", flush=True)
        model = HistGradientBoostingRegressor(**MODEL_PARAMS).fit(matrix[owner != number], target[owner != number])
        temporary = path.with_name(path.name + ".tmp")
        joblib.dump((vocabulary, model), temporary)
        temporary.replace(path)
    return paths


def fit_second(directory, names):
    features, targets = None, []
    filled = 0
    for name in names:
        with np.load(cache_file(directory, name), allow_pickle=False) as saved:
            values = saved["features"]
            if features is None:
                features = np.empty((len(names) * TOP_N, values.shape[1]), dtype=np.float32)
            features[filled:filled + len(values)] = values
            targets.append(saved["quality"])
            filled += len(values)
    print(f"Fitting second stage on {filled} boxes with {features.shape[1]} features", flush=True)
    return HistGradientBoostingRegressor(**SECOND_PARAMS).fit(features[:filled], np.concatenate(targets))


def quality_of(box, image_shape, group):
    _, quality, overlaps = boxes_and_quality(np.empty(image_shape, dtype=np.uint8), group,
                                             np.rint(box).astype(np.int32)[None])
    return float(quality[0]), bool(overlaps[0])


def tune_configuration(context, directory, model, names):
    """Choose blend and box fusion on training people the second stage did not see."""
    values = {(blend, fuse): [] for blend in BLENDS for fuse in FUSE_COUNTS}
    oracle = []
    for name in names:
        with np.load(cache_file(directory, name), allow_pickle=False) as saved:
            second = model.predict(saved["features"])
            boxes, first = saved["boxes"], saved["first"]
            oracle.append(float(saved["quality"].max()))
        shape = cv2.imread(str(image_path(context["images"], name))).shape
        for (blend, fuse), found in values.items():
            found.append(quality_of(final_box(boxes, first, second, blend, fuse), shape,
                                    context["groups"][name])[0])
    scores = {key: float(np.mean(found)) for key, found in values.items()}
    blend, fuse = max(scores, key=scores.get)
    table = {f"blend={b},fuse={f}": score for (b, f), score in scores.items()}
    return blend, fuse, table, float(np.mean(np.asarray(oracle) >= .5))


def prepare(annotations, images, root):
    context = load_context(annotations, images, root)
    first_dir, _ = model_directory(context)
    first_path = first_dir / "models.joblib"
    if not first_path.exists():
        raise FileNotFoundError(f"Run ranker_v2 training first: {first_path}")
    signature = stable_hash({"first": digest(first_path), "source": digest(__file__)})
    context["output"] = context["root"] / "reranker" / signature[:16]
    context["output"].mkdir(parents=True, exist_ok=True)
    context["first_path"] = first_path
    context["signature"] = signature
    return context


def train(annotations, images, root, workers=2):
    configure_opencv()
    context = prepare(annotations, images, root)
    output, ids = context["output"], context["training_ids"]
    print("Re-ranker output:", output, flush=True)
    if (output / "second_stage.joblib").exists():
        print("Already trained", flush=True)
        return output
    cache_dir = context["root"] / "ranker_v2" / ("cache_" + context["cache_key"][:16])
    missing = [name for name in ids if not cache_file(cache_dir, name).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are missing from the ranker_v2 cache: {cache_dir}")
    artifact = joblib.load(context["first_path"])
    folds = person_folds(ids, context["people"])
    with threadpool_limits(limits=1):
        fold_paths = fit_fold_models(context, cache_dir, output, artifact["vocabulary"], folds)
    samples = output / "samples"
    samples.mkdir(exist_ok=True)
    jobs = [(name, image_path(context["images"], name), cache_dir,
             context["cache_key"], fold_paths[folds[name]], cache_file(samples, name))
            for name in ids if not cache_file(samples, name).exists()]
    print(f"Top-{TOP_N} features: {len(ids) - len(jobs)} cached, {len(jobs)} to extract", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        try:
            futures = [pool.submit(training_job, *job) for job in jobs]
            for number, future in enumerate(as_completed(futures), 1):
                future.result()
                if number % 25 == 0 or number == len(jobs):
                    rate = (time.perf_counter() - started) / number
                    print(f"Extracted {number}/{len(jobs)} ({rate:.1f} s/image, "
                          f"about {rate * (len(jobs) - number) / 60:.0f} min left)", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    fit_ids, tune_ids = split_by_person(ids, context["people"])
    with threadpool_limits(limits=1):
        model = fit_second(samples, fit_ids)
        blend, fuse, table, recall = tune_configuration(context, samples, model, tune_ids)
        print("Tuning mean IoU on training people:", json.dumps(table, indent=2),
              f"\nSelected blend={blend}, fuse={fuse}; top-{TOP_N} recall@0.5={recall:.3f}", flush=True)
        model = fit_second(samples, ids)
    temporary = output / "second_stage.joblib.tmp"
    joblib.dump({"signature": context["signature"], "model": model, "blend": blend, "fuse": fuse}, temporary)
    temporary.replace(output / "second_stage.joblib")
    atomic_json(output / "tuning.json", {"blend": blend, "fuse": fuse, "tuning": table,
                                         "top_recall_0_50": recall})
    print("Training complete", flush=True)
    return output


def predict(image, vocabulary, first_model, second):
    """Return the first-stage box, the re-ranked box and the candidates they came from."""
    boxes = np.asarray(selective_search_boxes(image), dtype=np.int32).reshape(-1, 4)
    if not len(boxes):
        raise ValueError("Selective search produced no candidates")
    points, descriptors = sift_image(image)
    words = vocabulary.predict(descriptors) if len(descriptors) else np.empty(0, dtype=np.int32)
    first = proposal_features(image, boxes, points, words)
    scores = first_model.predict(first)
    indices = top_candidates(boxes, scores)
    second_scores = second["model"].predict(candidate_features(image, boxes, first, scores, indices))
    box = final_box(boxes[indices], scores[indices], second_scores, second["blend"], second["fuse"])
    return boxes[indices[0]], box, boxes, boxes[indices]


def validate(annotations, images, root):
    configure_opencv()
    context = prepare(annotations, images, root)
    output = context["output"]
    second = joblib.load(output / "second_stage.joblib")
    if second["signature"] != context["signature"]:
        raise ValueError("Re-ranker was trained with different code or first-stage model")
    artifact = joblib.load(context["first_path"])
    model_hash = digest(output / "second_stage.joblib")
    checkpoints, overlays = output / "validation", output / "overlays"
    checkpoints.mkdir(exist_ok=True)
    overlays.mkdir(exist_ok=True)
    ids = context["validation_ids"]
    rows = []
    with threadpool_limits(limits=1):
        for number, name in enumerate(ids, 1):
            path = checkpoints / (image_key(name)[:24] + ".json")
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved["model_hash"] != model_hash:
                    raise ValueError(f"Validation checkpoint mismatch: {name}")
                rows.extend(saved["rows"])
                continue
            image_file = image_path(context["images"], name)
            if context["settings"]["validation_images"].get(name) != digest(image_file):
                raise ValueError(f"Validation image has changed: {name}")
            image = cv2.imread(str(image_file))
            started = time.perf_counter()
            first_box, box, boxes, shortlist = predict(
                image, artifact["vocabulary"], artifact["models"][FIRST_STAGE], second)
            elapsed = time.perf_counter() - started
            group = context["groups"][name]
            truths, quality, _ = boxes_and_quality(image, group, boxes)
            _, short_quality, _ = boxes_and_quality(image, group, shortlist)
            result = []
            for method, chosen in ((FIRST_STAGE, first_box), ("reranked", box)):
                value, overlaps = quality_of(chosen, image.shape, group)
                result.append({"id": name, "user_id": context["people"][name], "method": method,
                               "iou": value, "overlaps_hand": overlaps, "oracle_iou": float(quality.max()),
                               "top_oracle_iou": float(short_quality.max()), "seconds": elapsed,
                               "box": np.rint(chosen).astype(int).tolist()})
            if number <= 20:
                save_overlay(image, truths, result[1]["box"], result[0]["box"], overlays / f"{number:03d}.jpg")
            atomic_json(path, {"model_hash": model_hash, "rows": result})
            rows.extend(result)
            if number % 10 == 0 or number == len(ids):
                print(f"Validated {number}/{len(ids)}", flush=True)
    pd.DataFrame(rows).to_csv(output / "predictions.csv", index=False)
    report = {
        "development_set": True, "validation_images": len(ids),
        "blend": second["blend"], "fuse": second["fuse"],
        "top_candidates_recall_0_50": float(np.mean([row["top_oracle_iou"] >= .5 for row in rows])),
        "metrics": {method: report_metrics(rows, method) for method in (FIRST_STAGE, "reranked")},
        "reranked_vs_first_stage": person_bootstrap(rows, "reranked", FIRST_STAGE),
    }
    atomic_json(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report
