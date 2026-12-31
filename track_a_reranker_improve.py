"""Test improvements to the second-stage re-ranker, one at a time.

Run `track_a_reranker_improve.ipynb` (train, then validate). It reuses the top-50
candidate features saved by `track_a_reranker.py`, which is left unchanged.
Every choice is made on training people; the 400 images only report the result.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import joblib
import numpy as np
import pandas as pd
import xgboost
from skimage.feature import hog
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from quality_ranking_experiment import boxes_and_quality
from track_a_detector import image_path
from track_a_proposal_oracle import atomic_json, digest, selective_search_boxes, stable_hash
from track_a_ranker_v2 import cache_file, configure_opencv, person_bootstrap, split_by_person
from track_a_reranker import (
    CROP, FIRST_STAGE, SECOND_PARAMS, TOP_N, candidate_features, crop_features, final_box, iou_to,
    prepare, top_candidates,
)
from track_a_selective_ranker import SEED, WORDS, image_key, proposal_features, save_overlay, sift_image


EXTRAS_VERSION = 1
HOG_SIZE = 900  # Grayscale HOG occupies the first columns of a second-stage row.
FIRST_SIZE = WORDS * 5 + 13
MIRROR_MIN_IOU = .3
CORRECT_MIN_IOU = .4
XGB_PARAMS = {"n_estimators": 800, "max_depth": 7, "learning_rate": .03, "min_child_weight": 20,
              "subsample": .8, "colsample_bytree": .3, "reg_lambda": 2., "tree_method": "hist",
              "max_bin": 255, "random_state": SEED, "n_jobs": 3}
BOX_PARAMS = {"max_iter": 200, "max_leaf_nodes": 31, "learning_rate": .05, "min_samples_leaf": 30,
              "max_features": .3, "early_stopping": False, "random_state": SEED}
BLENDS = (.75, 1.)
FUSE_COUNTS = (1, 5, 10, 20)
STRENGTHS = (0., .5, 1.)


def colour_hog(image, box):
    """HOG using, at each pixel, the colour channel with the strongest gradient."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    mx, my = round((x2 - x1) * .1), round((y2 - y1) * .1)
    tight = image[max(0, y1 - my):min(height, y2 + my), max(0, x1 - mx):min(width, x2 + mx)]
    crop = cv2.resize(tight, (CROP, CROP), interpolation=cv2.INTER_AREA)
    return hog(crop, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
               block_norm="L2-Hys", transform_sqrt=True, channel_axis=-1).astype(np.float32)


def mirror_first_features(rows):
    """First-stage features as seen in a left-right flipped image (visual words kept)."""
    result = rows.copy()
    for left, right in ((1, 2), (3, 4)):
        a, b = slice(WORDS * left, WORDS * (left + 1)), slice(WORDS * right, WORDS * (right + 1))
        result[:, a], result[:, b] = rows[:, b], rows[:, a]
    result[:, WORDS * 5 + 4] = 1 - rows[:, WORDS * 5 + 4]
    return result


def extra_features(image, boxes, features):
    flipped = cv2.flip(image, 1)
    mirrored_boxes = boxes.copy()
    mirrored_boxes[:, [0, 2]] = image.shape[1] - boxes[:, [2, 0]]
    mirrored = features.copy()
    start = features.shape[1] - FIRST_SIZE - 3
    mirrored[:, :start] = np.asarray([crop_features(flipped, box) for box in mirrored_boxes])
    mirrored[:, start:start + FIRST_SIZE] = mirror_first_features(features[:, start:start + FIRST_SIZE])
    return {"colour": np.asarray([colour_hog(image, box) for box in boxes]),
            "mirrored": mirrored,
            "mirrored_colour": np.asarray([colour_hog(flipped, box) for box in mirrored_boxes])}


def extra_job(image_file, sample_path, path):
    configure_opencv()
    image = cv2.imread(str(image_file))
    with np.load(sample_path, allow_pickle=False) as saved:
        boxes, features = saved["boxes"], saved["features"]
    with threadpool_limits(limits=1):
        extras = extra_features(image, boxes, features)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **extras)
    temporary.replace(path)


def best_truths(boxes, truths):
    return truths[np.argmax(np.stack([iou_to(truth, boxes) for truth in truths]), axis=0)]


def box_deltas(boxes, targets):
    boxes, targets = boxes.astype(np.float64), targets.astype(np.float64)
    size = boxes[:, 2:] - boxes[:, :2]
    target_size = targets[:, 2:] - targets[:, :2]
    shift = (targets[:, :2] + targets[:, 2:] - boxes[:, :2] - boxes[:, 2:]) / (2 * size)
    return np.concatenate([shift, np.log(target_size / size)], axis=1)


def apply_deltas(boxes, deltas, strength, shape):
    boxes = boxes.astype(np.float64)
    size = boxes[:, 2:] - boxes[:, :2]
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2 + strength * np.clip(deltas[:, :2], -.5, .5) * size
    half = size * np.exp(strength * np.clip(deltas[:, 2:], -.5, .5)) / 2
    result = np.concatenate([centre - half, centre + half], axis=1)
    return np.clip(result, 0, [shape[1], shape[0], shape[1], shape[0]])


def training_matrix(samples, extras, names, colour, mirrored):
    qualities = []
    for name in names:
        with np.load(cache_file(samples, name), allow_pickle=False) as saved:
            qualities.append(saved["quality"])
            width = saved["features"].shape[1]
    total = sum(len(q) for q in qualities)
    if mirrored:
        total += sum(int((q >= MIRROR_MIN_IOU).sum()) for q in qualities)
    matrix = np.empty((total, width), dtype=np.float32)
    target = np.empty(total, dtype=np.float32)
    filled = 0
    for name, quality in zip(names, qualities):
        with np.load(cache_file(samples, name), allow_pickle=False) as saved, \
                np.load(cache_file(extras, name), allow_pickle=False) as extra:
            parts = [(saved["features"], "colour", np.arange(len(quality)))]
            if mirrored:
                parts.append((extra["mirrored"], "mirrored_colour", np.flatnonzero(quality >= MIRROR_MIN_IOU)))
            for rows, colour_key, keep in parts:
                stop = filled + len(keep)
                matrix[filled:stop] = rows[keep]
                if colour:
                    matrix[filled:stop, :HOG_SIZE] = extra[colour_key][keep]
                target[filled:stop] = quality[keep]
                filled = stop
    return matrix, target


def fit_ranker(samples, extras, names, colour, mirrored, learner):
    matrix, target = training_matrix(samples, extras, names, colour, mirrored)
    print(f"  fitting {learner} on {len(matrix)} boxes (colour={colour}, mirrored={mirrored})", flush=True)
    if learner == "xgboost":
        return xgboost.XGBRegressor(**XGB_PARAMS).fit(matrix, target)
    params = dict(SECOND_PARAMS, max_iter=800, learning_rate=.03) if learner == "more_trees" else SECOND_PARAMS
    return HistGradientBoostingRegressor(**params).fit(matrix, target)


def fit_box_model(samples, extras, names, colour, truths):
    rows, targets = [], []
    for name in names:
        with np.load(cache_file(samples, name), allow_pickle=False) as saved:
            keep = saved["quality"] >= CORRECT_MIN_IOU
            if not keep.any():
                continue
            features, boxes = saved["features"][keep], saved["boxes"][keep]
        if colour:
            with np.load(cache_file(extras, name), allow_pickle=False) as extra:
                features[:, :HOG_SIZE] = extra["colour"][keep]
        rows.append(features)
        targets.append(box_deltas(boxes, best_truths(boxes, truths[name][0])))
    matrix, target = np.concatenate(rows), np.concatenate(targets)
    print(f"  fitting box correction on {len(matrix)} good boxes", flush=True)
    return [HistGradientBoostingRegressor(**BOX_PARAMS).fit(matrix, target[:, i]) for i in range(4)]


def predict_deltas(box_models, features):
    return np.stack([model.predict(features) for model in box_models], axis=1)


def read_tuning_rows(samples, extras, names):
    rows = []
    for name in names:
        with np.load(cache_file(samples, name), allow_pickle=False) as saved, \
                np.load(cache_file(extras, name), allow_pickle=False) as extra:
            colour = saved["features"].copy()
            colour[:, :HOG_SIZE] = extra["colour"]
            rows.append({"name": name, "plain": saved["features"], "colour": colour,
                         "boxes": saved["boxes"], "first": saved["first"]})
    return rows


def evaluate(rows, truths, scores, deltas=None, strengths=(0.,)):
    """Per-image IoU for every blend/fusion/correction setting; return the best one."""
    found = {(b, f, s): [] for b in BLENDS for f in FUSE_COUNTS for s in strengths}
    for number, row in enumerate(rows):
        image_truths, shape = truths[row["name"]]
        corrected = {s: (row["boxes"] if s == 0 else apply_deltas(row["boxes"], deltas[number], s, shape))
                     for s in strengths}
        for (blend, fuse, strength), values in found.items():
            box = final_box(corrected[strength], row["first"], scores[number], blend, fuse)
            values.append(float(iou_to(np.rint(box), image_truths).max()))
    best = max(found, key=lambda key: np.mean(found[key]))
    return best, np.asarray(found[best])


def summarise(values):
    return {"mean_iou": float(values.mean()), "iou_ge_0_50": float((values >= .5).mean()),
            "iou_ge_0_75": float((values >= .75).mean())}


def select(samples, extras, fit_ids, tune_ids, truths):
    rows = read_tuning_rows(samples, extras, tune_ids)
    results, scores, settings, fitted = {}, {}, {}, {}

    def score(label, colour, predictions):
        settings[label], values = evaluate(rows, truths, predictions)
        scores[label], results[label] = predictions, summarise(values)
        print(f"{label}: {results[label]} (blend, fuse, correction) = {settings[label]}", flush=True)

    def run(label, colour, mirrored, learner):
        model = fit_ranker(samples, extras, fit_ids, colour, mirrored, learner)
        key = "colour" if colour else "plain"
        fitted[label] = {"colour": colour, "mirrored": mirrored, "learners": [learner]}
        score(label, colour, [model.predict(row[key]) for row in rows])

    def average(label, first, second):
        fitted[label] = dict(fitted[first], learners=fitted[first]["learners"] + fitted[second]["learners"])
        score(label, fitted[label]["colour"], [(a + b) / 2 for a, b in zip(scores[first], scores[second])])

    run("baseline", False, False, "baseline")
    run("colour_hog", True, False, "baseline")
    run("mirrored", False, True, "baseline")
    run("more_trees", False, False, "more_trees")
    run("xgboost", False, False, "xgboost")
    average("baseline_plus_xgboost", "baseline", "xgboost")

    # Combine only the changes that helped on their own.
    base = results["baseline"]["mean_iou"]
    colour = results["colour_hog"]["mean_iou"] > base
    mirrored = results["mirrored"]["mean_iou"] > base
    learner = max(("baseline", "more_trees", "xgboost"),
                  key=lambda name: results[name]["mean_iou"])
    if colour or mirrored:
        run("combined", colour, mirrored, learner)
        if learner != "baseline":
            run("combined_hgb", colour, mirrored, "baseline")
            average("combined_average", "combined", "combined_hgb")

    chosen = max(results, key=lambda name: results[name]["mean_iou"])
    spec = fitted[chosen]
    box_models = fit_box_model(samples, extras, fit_ids, spec["colour"], truths)
    key = "colour" if spec["colour"] else "plain"
    deltas = [predict_deltas(box_models, row[key]) for row in rows]
    setting, values = evaluate(rows, truths, scores[chosen], deltas, STRENGTHS)
    results[chosen + "+box_correction"] = summarise(values)
    print(f"With box correction: {summarise(values)} (blend, fuse, correction) = {setting}", flush=True)
    return dict(spec, name=chosen, blend=setting[0], fuse=setting[1], strength=setting[2]), results


def prepare_improve(annotations, images, root):
    context = prepare(annotations, images, root)
    base = context["output"]
    if not (base / "second_stage.joblib").exists():
        raise FileNotFoundError(f"Run track_a_reranker.ipynb first: {base}")
    context["samples"] = base / "samples"
    context["extras"] = base / f"extras_v{EXTRAS_VERSION}"
    signature = stable_hash({"base": context["signature"], "source": digest(__file__),
                             "xgboost": xgboost.__version__})
    context["improve"] = context["root"] / "reranker_improve" / signature[:16]
    context["improve_signature"] = signature
    context["extras"].mkdir(exist_ok=True)
    context["improve"].mkdir(parents=True, exist_ok=True)
    return context


def train(annotations, images, root, workers=2):
    configure_opencv()
    context = prepare_improve(annotations, images, root)
    output, ids = context["improve"], context["training_ids"]
    samples, extras = context["samples"], context["extras"]
    print("Output:", output, flush=True)
    if (output / "final.joblib").exists():
        print("Already trained", flush=True)
        return output
    jobs = [(image_path(context["images"], name), cache_file(samples, name), cache_file(extras, name))
            for name in ids if not cache_file(extras, name).exists()]
    print(f"Colour and mirrored features: {len(ids) - len(jobs)} cached, {len(jobs)} to extract", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        try:
            futures = [pool.submit(extra_job, *job) for job in jobs]
            for number, future in enumerate(as_completed(futures), 1):
                future.result()
                if number % 100 == 0 or number == len(jobs):
                    rate = (time.perf_counter() - started) / number
                    print(f"Extracted {number}/{len(jobs)}, about {rate * (len(jobs) - number) / 60:.0f} "
                          "min left", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    fit_ids, tune_ids = split_by_person(ids, context["people"])
    truths = {}
    for name in ids:
        image = cv2.imread(str(image_path(context["images"], name)))
        boxes, _, _ = boxes_and_quality(image, context["groups"][name], np.array([[0, 0, 1, 1]], np.int32))
        truths[name] = (np.asarray(boxes), image.shape)
    with threadpool_limits(limits=3):
        choice, results = select(samples, extras, fit_ids, tune_ids, truths)
        print("Selected:", json.dumps(choice), "\nRefitting on all training images", flush=True)
        models = [fit_ranker(samples, extras, ids, choice["colour"], choice["mirrored"], learner)
                  for learner in choice["learners"]]
        box_models = (fit_box_model(samples, extras, ids, choice["colour"], truths)
                      if choice["strength"] else None)
    temporary = output / "final.joblib.tmp"
    joblib.dump({"signature": context["improve_signature"], "choice": choice, "models": models,
                 "box_models": box_models, "tuning": results}, temporary)
    temporary.replace(output / "final.joblib")
    atomic_json(output / "tuning.json", {"selected": choice, "training_people": results})
    print(json.dumps(results, indent=2), flush=True)
    return output


def predict(image, vocabulary, first_model, final):
    choice = final["choice"]
    boxes = np.asarray(selective_search_boxes(image), dtype=np.int32).reshape(-1, 4)
    if not len(boxes):
        raise ValueError("Selective search produced no candidates")
    points, descriptors = sift_image(image)
    words = vocabulary.predict(descriptors) if len(descriptors) else np.empty(0, dtype=np.int32)
    first = proposal_features(image, boxes, points, words)
    first_scores = first_model.predict(first)
    indices = top_candidates(boxes, first_scores)
    features = candidate_features(image, boxes, first, first_scores, indices)
    shortlist = boxes[indices]
    if choice["colour"]:
        features[:, :HOG_SIZE] = [colour_hog(image, box) for box in shortlist]
    scores = np.mean([model.predict(features) for model in final["models"]], axis=0)
    candidates = shortlist
    if choice["strength"]:
        candidates = apply_deltas(shortlist, predict_deltas(final["box_models"], features),
                                  choice["strength"], image.shape)
    return final_box(candidates, first_scores[indices], scores, choice["blend"], choice["fuse"]), shortlist


def validate(annotations, images, root):
    configure_opencv()
    context = prepare_improve(annotations, images, root)
    output = context["improve"]
    final = joblib.load(output / "final.joblib")
    if final["signature"] != context["improve_signature"]:
        raise ValueError("Model was trained with different code or inputs")
    artifact = joblib.load(context["first_path"])
    current = pd.read_csv(context["output"] / "predictions.csv", dtype={"id": str, "user_id": str})
    current = {row["id"]: row for row in current[current.method == "reranked"].to_dict("records")}
    model_hash = digest(output / "final.joblib")
    checkpoints, overlays = output / "validation", output / "overlays"
    checkpoints.mkdir(exist_ok=True)
    overlays.mkdir(exist_ok=True)
    ids = context["validation_ids"]
    rows = []
    with threadpool_limits(limits=1):
        for number, name in enumerate(ids, 1):
            previous = current[name]
            path = checkpoints / (image_key(name)[:24] + ".json")
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved["model_hash"] != model_hash:
                    raise ValueError(f"Validation checkpoint mismatch: {name}")
                row = saved["row"]
            else:
                image_file = image_path(context["images"], name)
                if context["settings"]["validation_images"].get(name) != digest(image_file):
                    raise ValueError(f"Validation image has changed: {name}")
                image = cv2.imread(str(image_file))
                started = time.perf_counter()
                box, shortlist = predict(image, artifact["vocabulary"], artifact["models"][FIRST_STAGE], final)
                elapsed = time.perf_counter() - started
                truths, _, _ = boxes_and_quality(image, context["groups"][name], shortlist)
                box = np.rint(box).astype(int)
                row = {"id": name, "user_id": context["people"][name], "method": "improved",
                       "iou": float(iou_to(box, np.asarray(truths)).max()), "seconds": elapsed,
                       "box": box.tolist()}
                if number <= 20:
                    save_overlay(image, truths, row["box"], json.loads(previous["box"]),
                                 overlays / f"{number:03d}.jpg")
                atomic_json(path, {"model_hash": model_hash, "row": row})
            rows.append(row)
            rows.append({"id": name, "user_id": row["user_id"], "method": "current_reranker",
                         "iou": float(previous["iou"])})
            if number % 10 == 0 or number == len(ids):
                print(f"Validated {number}/{len(ids)}", flush=True)
    report = {
        "development_set": True, "validation_images": len(ids), "selected": final["choice"],
        "metrics": {method: summarise(np.asarray([r["iou"] for r in rows if r["method"] == method]))
                    for method in ("current_reranker", "improved")},
        "improved_vs_current": person_bootstrap(rows, "improved", "current_reranker"),
    }
    atomic_json(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report
