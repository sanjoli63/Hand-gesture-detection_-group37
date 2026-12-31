"""Stacked localisation cascade on top of the corrected-box pipeline.

Run `track_a_cascade.ipynb` (train, then validate). Starting from the corrected
shortlist it adds shifted/resized copies of the best boxes, scores them with a
ranker trained on such boxes, corrects the winners and scores them again.
Shortlist size, jitter, correction strength and fusion are chosen on unseen
training images. Earlier models and caches are only read.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import joblib
import numpy as np
import xgboost
from threadpoolctl import threadpool_limits

import track_a_rescore as rescore
import track_a_reranker_improve as improve
from quality_ranking_experiment import boxes_and_quality
from track_a_detector import image_path
from track_a_proposal_oracle import atomic_json, digest, selective_search_boxes, stable_hash
from track_a_ranker_v2 import cache_file, configure_opencv, person_bootstrap, split_by_person
from track_a_reranker import (FIRST_STAGE, candidate_features, crop_features, final_box, iou_to,
                              person_folds, top_candidates)
from track_a_selective_ranker import SEED, image_key, proposal_features, save_overlay, sift_image


TRAIN_SEEDS, JITTERS = 4, 6
INFERENCE_SEEDS = 8
JITTER_RANGE = .2
CORRECTED = 20
MIRROR_MIN_IOU = .3
CORRECT_MIN_IOU = .4
SHORTLISTS = (50, 100)
JITTER_OPTIONS = (False, True)
STRENGTHS = (0., .5, 1.)
FUSE_COUNTS = (1, 5, 10, 20, 40)
TUNE_IMAGES = 300
RANKER_ROUNDS, BOX_ROUNDS = 1200, 500
RANKER_PARAMS = {"objective": "reg:squarederror", "eta": .03, "max_depth": 8, "min_child_weight": 20,
                 "subsample": .8, "colsample_bytree": .3, "lambda": 2., "tree_method": "hist",
                 "max_bin": 255, "seed": SEED, "nthread": 3, "max_cached_hist_node": 64}
BATCH_IMAGES = 200
BOX_PARAMS = dict(RANKER_PARAMS, max_depth=6)

_LOADED = {}


def load(path):
    if path not in _LOADED:
        _LOADED[path] = joblib.load(path)
    return _LOADED[path]


def jitter(boxes, count, shape, rng):
    """`count` shifted and resized copies of every box."""
    repeated = np.repeat(boxes, count, axis=0)
    deltas = rng.uniform(-JITTER_RANGE, JITTER_RANGE, (len(repeated), 4))
    return rescore.integer_boxes(improve.apply_deltas(repeated, deltas, 1., shape), shape)


def describe(image, boxes, points, words, first_model):
    """Feature rows that do not depend on which other boxes are scored with them."""
    first = proposal_features(image, boxes, points, words)
    scores = first_model.predict(first)
    rows = [np.concatenate([crop_features(image, box), row, [score]])
            for box, row, score in zip(boxes, first, scores)]
    return np.asarray(rows, dtype=np.float32)


def mirrored(image, boxes, rows, deltas):
    """The same boxes, rows and correction targets in the left-right flipped image."""
    flipped = cv2.flip(image, 1)
    mirrored_boxes = boxes.copy()
    mirrored_boxes[:, [0, 2]] = image.shape[1] - boxes[:, [2, 0]]
    start = rows.shape[1] - improve.FIRST_SIZE - 1
    result = rows.copy()
    result[:, :start] = [crop_features(flipped, box) for box in mirrored_boxes]
    result[:, start:-1] = improve.mirror_first_features(rows[:, start:-1])
    return result, deltas * np.array([-1, 1, 1, 1], dtype=np.float32)


def training_job(image_id, image_file, sample_path, first_path, path):
    configure_opencv()
    artifact = load(first_path)
    vocabulary, first_model = artifact["vocabulary"], artifact["models"][FIRST_STAGE]
    image = cv2.imread(str(image_file))
    if image is None:
        raise FileNotFoundError(f"Unreadable training image: {image_file}")
    with np.load(sample_path, allow_pickle=False) as saved:
        features, boxes, quality, truths = (saved[k] for k in ("features", "boxes", "quality", "truths"))
    with threadpool_limits(limits=1):
        keep = rescore.sampled_indices(quality, image_id)
        rows, chosen = features[keep, :-2], boxes[keep]
        order = np.argsort(-quality, kind="stable")[:TRAIN_SEEDS]
        seeds = boxes[order[quality[order] >= MIRROR_MIN_IOU]]
        if len(seeds):
            points, descriptors = sift_image(image)
            words = vocabulary.predict(descriptors) if len(descriptors) else np.empty(0, dtype=np.int32)
            rng = np.random.default_rng(int(image_key("cascade:" + image_id)[:16], 16))
            extra = jitter(seeds, JITTERS, image.shape, rng)
            rows = np.concatenate([rows, describe(image, extra, points, words, first_model)])
            chosen = np.concatenate([chosen, extra])
        values = np.asarray([iou_to(box, truths).max() for box in chosen], dtype=np.float32)
        deltas = improve.box_deltas(chosen, improve.best_truths(chosen, truths)).astype(np.float32)
        good = values >= MIRROR_MIN_IOU
        if good.any():
            flipped_rows, flipped_deltas = mirrored(image, chosen[good], rows[good], deltas[good])
            rows = np.concatenate([rows, flipped_rows])
            deltas = np.concatenate([deltas, flipped_deltas])
            values = np.concatenate([values, values[good]])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, features=rows, quality=values, deltas=deltas)
    temporary.replace(path)


class Batches(xgboost.DataIter):
    """Feeds saved rows to XGBoost in pieces, so the full float table never exists in memory."""

    def __init__(self, paths, min_quality):
        self.paths, self.min_quality, self.start = paths, min_quality, 0
        super().__init__()

    def reset(self):
        self.start = 0

    def next(self, input_data):
        if self.start >= len(self.paths):
            return 0
        features, labels = [], []
        for path in self.paths[self.start:self.start + BATCH_IMAGES]:
            with np.load(path, allow_pickle=False) as saved:
                keep = saved["quality"] >= self.min_quality
                features.append(saved["features"][keep])
                labels.append(saved["quality"][keep])
        self.start += BATCH_IMAGES
        input_data(data=np.concatenate(features), label=np.concatenate(labels))
        return 1


def fit_models(samples, names, path):
    paths = [cache_file(samples, name) for name in names]
    data = xgboost.QuantileDMatrix(Batches(paths, 0.), max_bin=255)
    print(f"Fitting ranker on {data.num_row()} boxes", flush=True)
    ranker = xgboost.train(RANKER_PARAMS, data, RANKER_ROUNDS)
    del data
    deltas = []
    for sample in paths:
        with np.load(sample, allow_pickle=False) as saved:
            deltas.append(saved["deltas"][saved["quality"] >= CORRECT_MIN_IOU])
    good_deltas = np.concatenate(deltas)
    print(f"Fitting box correction on {len(good_deltas)} boxes", flush=True)
    data = xgboost.QuantileDMatrix(Batches(paths, CORRECT_MIN_IOU), max_bin=255)
    box_models = []
    for number in range(4):
        data.set_label(good_deltas[:, number])
        box_models.append(xgboost.train(BOX_PARAMS, data, BOX_ROUNDS))
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump({"ranker": ranker, "box_models": box_models}, temporary)
    temporary.replace(path)


def shortlist_boxes(image, first_model, box_models, strength, points, words):
    """Corrected shortlist, best first-stage boxes first (as in the rescore pipeline)."""
    boxes = np.asarray(selective_search_boxes(image), dtype=np.int32).reshape(-1, 4)
    if not len(boxes):
        raise ValueError("Selective search produced no candidates")
    first = proposal_features(image, boxes, points, words)
    scores = first_model.predict(first)
    indices = top_candidates(boxes, scores, count=max(SHORTLISTS))
    features = candidate_features(image, boxes, first, scores, indices)
    corrected = rescore.first_correction(features, boxes[indices], box_models, strength, image.shape)
    return rescore.integer_boxes(corrected, image.shape)


def cascade(image, start, points, words, first_model, models, jitters, strengths, fuses):
    """Final boxes for every (jitter, strength, fuse) setting, and all boxes considered."""
    ranker, box_models = models["ranker"], models["box_models"]
    rows = describe(image, start, points, words, first_model)
    scores = ranker.inplace_predict(rows)
    results, considered = {}, [start]
    for use_jitter in jitters:
        boxes, pool_rows, pool_scores = start, rows, scores
        if use_jitter:
            seeds = start[top_candidates(start, scores, count=INFERENCE_SEEDS)]
            extra = jitter(seeds, JITTERS, image.shape, np.random.default_rng(SEED))
            extra_rows = describe(image, extra, points, words, first_model)
            boxes = np.concatenate([start, extra])
            pool_rows = np.concatenate([rows, extra_rows])
            pool_scores = np.concatenate([scores, ranker.inplace_predict(extra_rows)])
            considered.append(extra)
        best = top_candidates(boxes, pool_scores, count=CORRECTED)
        deltas = np.stack([model.inplace_predict(pool_rows[best]) for model in box_models], axis=1)
        for strength in strengths:
            all_boxes, all_scores = boxes, pool_scores
            if strength:
                moved = rescore.integer_boxes(
                    improve.apply_deltas(boxes[best], deltas, strength, image.shape), image.shape)
                moved_scores = ranker.inplace_predict(describe(image, moved, points, words, first_model))
                all_boxes = np.concatenate([boxes, moved])
                all_scores = np.concatenate([pool_scores, moved_scores])
                considered.append(moved)
            for fuse in fuses:
                results[(use_jitter, strength, fuse)] = np.rint(
                    final_box(all_boxes, all_scores, all_scores, 1., fuse)).astype(int)
    return results, np.concatenate(considered)


def read_models(path):
    models = load(path)
    for booster in [models["ranker"], *models["box_models"]]:
        booster.set_param({"nthread": 1})
    return models


def image_words(image, vocabulary):
    points, descriptors = sift_image(image)
    words = vocabulary.predict(descriptors) if len(descriptors) else np.empty(0, dtype=np.int32)
    return points, words


def tune_job(image_file, truths, first_path, fold_path, strength, model_path, path):
    """IoU of every setting on one training image not used to fit the cascade."""
    configure_opencv()
    artifact, models = load(first_path), read_models(model_path)
    vocabulary, first_model = artifact["vocabulary"], artifact["models"][FIRST_STAGE]
    image = cv2.imread(str(image_file))
    with threadpool_limits(limits=1):
        points, words = image_words(image, vocabulary)
        start = shortlist_boxes(image, first_model, load(fold_path)["boxes"], strength, points, words)
        values = {}
        for size in SHORTLISTS:
            results, _ = cascade(image, start[:size], points, words, first_model, models,
                                 JITTER_OPTIONS, STRENGTHS, FUSE_COUNTS)
            for (use_jitter, amount, fuse), box in results.items():
                name = f"shortlist={size},jitter={int(use_jitter)},strength={amount},fuse={fuse}"
                values[name] = float(iou_to(box, truths).max())
    atomic_json(path, values)


def predict(image, vocabulary, first_model, baseline, models, choice):
    points, words = image_words(image, vocabulary)
    start = shortlist_boxes(image, first_model, baseline["box_models"], baseline["choice"]["strength"],
                            points, words)[:choice["shortlist"]]
    setting = (choice["jitter"], choice["strength"], choice["fuse"])
    results, considered = cascade(image, start, points, words, first_model, models,
                                  (setting[0],), (setting[1],), (setting[2],))
    return results[setting], considered


def validation_job(image_file, first_path, baseline_path, model_path, choice, truths,
                   overlay, previous_box, row, path, model_hash):
    configure_opencv()
    artifact, baseline, models = load(first_path), load(baseline_path), read_models(model_path)
    image = cv2.imread(str(image_file))
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        box, considered = predict(image, artifact["vocabulary"], artifact["models"][FIRST_STAGE],
                                  baseline, models, choice)
    row = dict(row, iou=float(iou_to(box, truths).max()), box=box.tolist(),
               seconds=time.perf_counter() - started,
               pool_oracle=float(max(iou_to(truth, considered).max() for truth in truths)))
    if overlay:
        # Left panel: cascade. Right panel: rescored model.
        save_overlay(image, truths, row["box"], previous_box, overlay)
    atomic_json(path, {"model_hash": model_hash, "row": row})


def run_jobs(function, jobs, workers, label):
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        try:
            futures = [pool.submit(function, *job) for job in jobs]
            for number, future in enumerate(as_completed(futures), 1):
                future.result()
                if number % 25 == 0 or number == len(jobs):
                    rate = (time.perf_counter() - started) / number
                    print(f"{label} {number}/{len(jobs)} ({rate:.1f} s/image, "
                          f"about {rate * (len(jobs) - number) / 60:.0f} min left)", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def truth_boxes(context, name, image_file):
    image = cv2.imread(str(image_file))
    return np.asarray(boxes_and_quality(image, context["groups"][name],
                                        np.array([[0, 0, 1, 1]], np.int32))[0])


def prepare(annotations, images, root):
    context = rescore.prepare(annotations, images, root)
    ids = context["old_ids"] + context["new_ids"]
    missing = [name for name in ids if not cache_file(context["rescore"] / "samples", name).exists()]
    if missing or not (context["rescore"] / "final.joblib").exists():
        raise FileNotFoundError(f"Run track_a_rescore.ipynb first: {context['rescore']}")
    signature = stable_hash({"rescore": context["rescore_signature"], "source": digest(__file__),
                             "xgboost": xgboost.__version__})
    context["cascade_signature"] = signature
    context["cascade"] = context["root"] / "cascade" / signature[:16]
    context["cascade"].mkdir(parents=True, exist_ok=True)
    context["folds"] = person_folds(ids, context["people"], folds=rescore.refinement.FOLDS)
    return context


def train(annotations, images, root, workers=2):
    configure_opencv()
    context = prepare(annotations, images, root)
    output = context["cascade"]
    print("Output:", output, flush=True)
    if (output / "final.joblib").exists():
        print("Already trained", flush=True)
        return output
    ids = context["old_ids"] + context["new_ids"]
    samples = output / "samples"
    samples.mkdir(exist_ok=True)
    jobs = [(name, image_path(context["images"], name),
             cache_file(context["rescore"] / "samples", name), context["first_path"],
             cache_file(samples, name))
            for name in ids if not cache_file(samples, name).exists()]
    print(f"Jittered samples: {len(ids) - len(jobs)} cached, {len(jobs)} to extract", flush=True)
    if jobs:
        run_jobs(training_job, jobs, workers, "Extracted")

    # Tune on added images only: the first stage never saw any of them.
    tune_ids = split_by_person(context["new_ids"], context["people"])[1]
    held = {context["people"][name] for name in tune_ids}
    fit_ids = [name for name in ids if context["people"][name] not in held]
    tune_ids = tune_ids[:TUNE_IMAGES]
    if not fit_ids or not tune_ids:
        raise ValueError("Need both fitting and tuning images")
    fit_only = output / "fit_only.joblib"
    with threadpool_limits(limits=3):
        if not fit_only.exists():
            fit_models(samples, fit_ids, fit_only)
    tuning = output / "tuning"
    tuning.mkdir(exist_ok=True)
    strength = joblib.load(context["baseline"])["choice"]["strength"]
    jobs = []
    for name in tune_ids:
        path = tuning / (image_key(name)[:24] + ".json")
        if not path.exists():
            image_file = image_path(context["images"], name)
            jobs.append((image_file, truth_boxes(context, name, image_file), context["first_path"],
                         context["rescore"] / f"fold_{context['folds'][name]}.joblib", strength,
                         fit_only, path))
    print(f"Tuning images: {len(tune_ids) - len(jobs)} cached, {len(jobs)} to score", flush=True)
    if jobs:
        run_jobs(tune_job, jobs, workers, "Tuned")
    values = [json.loads((tuning / (image_key(name)[:24] + ".json")).read_text(encoding="utf-8"))
              for name in tune_ids]
    scores = {setting: float(np.mean([row[setting] for row in values])) for setting in values[0]}
    best = max(scores, key=scores.get)
    parts = dict(part.split("=") for part in best.split(","))
    choice = {"shortlist": int(parts["shortlist"]), "jitter": bool(int(parts["jitter"])),
              "strength": float(parts["strength"]), "fuse": int(parts["fuse"]),
              "tuning_mean_iou": scores[best]}
    print("Best settings on unseen training images:")
    for setting in sorted(scores, key=scores.get, reverse=True)[:8]:
        print(f"  {setting}: {scores[setting]:.4f}")
    atomic_json(output / "tuning.json", {"selected": choice, "settings": scores})

    print("Refitting on all training images", flush=True)
    with threadpool_limits(limits=3):
        fit_models(samples, ids, output / "models.joblib")
    saved = joblib.load(output / "models.joblib")
    temporary = output / "final.joblib.tmp"
    joblib.dump(dict(saved, signature=context["cascade_signature"], choice=choice), temporary)
    temporary.replace(output / "final.joblib")
    print("Training complete", flush=True)
    return output


def validate(annotations, images, root, workers=2):
    configure_opencv()
    context = prepare(annotations, images, root)
    output = context["cascade"]
    final_path = output / "final.joblib"
    final = joblib.load(final_path)
    if final["signature"] != context["cascade_signature"]:
        raise ValueError("Model does not match the code or training data")
    previous_hash = digest(context["rescore"] / "final.joblib")
    model_hash = digest(final_path)
    checkpoints, overlays = output / "validation", output / "overlays"
    checkpoints.mkdir(exist_ok=True)
    overlays.mkdir(exist_ok=True)
    ids = context["validation_ids"]
    previous_rows, jobs = {}, []
    for number, name in enumerate(ids, 1):
        filename = image_key(name)[:24] + ".json"
        previous = json.loads((context["rescore"] / "validation" / filename).read_text(encoding="utf-8"))
        if previous["model_hash"] != previous_hash or previous["row"]["id"] != name:
            raise ValueError(f"Rescored checkpoint mismatch: {name}")
        previous_rows[name] = previous["row"]
        path = checkpoints / filename
        if path.exists():
            continue
        image_file = image_path(context["images"], name)
        if context["settings"]["validation_images"].get(name) != digest(image_file):
            raise ValueError(f"Validation image has changed: {name}")
        jobs.append((image_file, context["first_path"], context["baseline"], final_path, final["choice"],
                     truth_boxes(context, name, image_file),
                     overlays / f"{number:03d}.jpg" if number <= 20 else None, previous["row"]["box"],
                     {"id": name, "user_id": context["people"][name], "method": "cascade"},
                     path, model_hash))
    print(f"Validation images: {len(ids) - len(jobs)} cached, {len(jobs)} to predict", flush=True)
    if jobs:
        run_jobs(validation_job, jobs, workers, "Validated")
    rows = []
    for name in ids:
        saved = json.loads((checkpoints / (image_key(name)[:24] + ".json")).read_text(encoding="utf-8"))
        if saved["model_hash"] != model_hash:
            raise ValueError(f"Validation checkpoint mismatch: {name}")
        rows.extend([previous_rows[name], saved["row"]])
    oracle = np.asarray([row["pool_oracle"] for row in rows if row["method"] == "cascade"])
    report = {
        "development_set": True, "validation_images": len(ids), "selected": final["choice"],
        "metrics": {method: improve.summarise(np.asarray([r["iou"] for r in rows if r["method"] == method]))
                    for method in ("rescored", "cascade")},
        "cascade_vs_rescored": person_bootstrap(rows, "cascade", "rescored"),
        "cascade_pool_oracle": improve.summarise(oracle),
        "note": "The reused validation set is for development; confirm on new people.",
    }
    atomic_json(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report
