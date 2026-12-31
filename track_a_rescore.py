"""Re-score corrected candidates and learn a second box correction."""
from __future__ import annotations

import json
import time

import cv2
import joblib
import numpy as np
import xgboost
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import track_a_refinement as refinement
import track_a_reranker_improve as improve
from quality_ranking_experiment import boxes_and_quality
from track_a_detector import image_path
from track_a_proposal_oracle import atomic_json, digest, selective_search_boxes, stable_hash
from track_a_ranker_v2 import cache_file, configure_opencv, person_bootstrap, split_by_person
from track_a_reranker import (FIRST_STAGE, candidate_features, final_box, iou_to,
                              person_folds, top_candidates)
from track_a_selective_ranker import image_key, proposal_features, sift_image


PER_GRADE = 8
STRENGTHS = (0.0, 0.5, 1.0)
FUSE_COUNTS = (1, 5, 10, 20)
MIN_CORRECTION_IOU = 0.4


def integer_boxes(boxes, shape):
    """Make corrected boxes usable for feature extraction, including tiny edge boxes."""
    height, width = shape[:2]
    rounded = np.rint(boxes).astype(np.int32)
    rounded[:, 0] = np.clip(rounded[:, 0], 0, width - 1)
    rounded[:, 1] = np.clip(rounded[:, 1], 0, height - 1)
    rounded[:, 2] = np.maximum(rounded[:, 0] + 1, np.clip(rounded[:, 2], 0, width))
    rounded[:, 3] = np.maximum(rounded[:, 1] + 1, np.clip(rounded[:, 3], 0, height))
    return rounded


def corrected_features(image, boxes, vocabulary, first_model):
    """Recompute all features, including the first-stage score, for corrected boxes."""
    boxes = integer_boxes(boxes, image.shape)
    points, descriptors = sift_image(image)
    words = vocabulary.predict(descriptors) if len(descriptors) else np.empty(0, dtype=np.int32)
    first = proposal_features(image, boxes, points, words)
    scores = first_model.predict(first)
    order = np.argsort(-scores, kind="stable")
    return boxes[order], candidate_features(image, boxes, first, scores, order)


def first_correction(features, boxes, box_models, strength, shape):
    return improve.apply_deltas(boxes, improve.predict_deltas(box_models, features), strength, shape)


def generate_row(image, group, sample, models, choice, vocabulary, first_model):
    with np.load(sample, allow_pickle=False) as saved:
        features, boxes = saved["features"], saved["boxes"]
        first = saved["first"] if "first" in saved else features[:, -3]
    if not len(boxes):
        raise ValueError(f"No training candidates in {sample}")
    scores = models["ranker"].predict(features)
    corrected = first_correction(features, boxes, models["boxes"], choice["strength"], image.shape)
    baseline = np.rint(final_box(corrected, first, scores, choice["blend"], choice["fuse"]))
    corrected, features = corrected_features(image, corrected, vocabulary, first_model)
    truths, quality, _ = boxes_and_quality(image, group, corrected)
    return {"features": features, "boxes": corrected, "quality": quality.astype(np.float32),
            "targets": improve.box_deltas(corrected, improve.best_truths(corrected, truths)).astype(np.float32),
            "truths": truths, "shape": np.asarray(image.shape, dtype=np.int32),
            "baseline": baseline.astype(np.int32)}


def prepare(annotations, images, root):
    context = refinement.prepare(annotations, images, root)
    signature = stable_hash({"baseline": digest(context["baseline"]),
                             "refinement_source": digest(refinement.__file__),
                             "source": digest(__file__)})
    context["rescore_signature"] = signature
    context["rescore"] = context["root"] / "rescore" / signature[:16]
    context["rescore"].mkdir(parents=True, exist_ok=True)
    return context


def extract_training_rows(context):
    ids = context["old_ids"] + context["new_ids"]
    folds = person_folds(ids, context["people"], folds=refinement.FOLDS)
    samples = context["rescore"] / "samples"
    samples.mkdir(exist_ok=True)
    artifact = joblib.load(context["first_path"])
    vocabulary, first_model = artifact["vocabulary"], artifact["models"][FIRST_STAGE]
    choice = joblib.load(context["baseline"])["choice"]
    for fold in range(refinement.FOLDS):
        fit_ids = [name for name in ids if folds[name] != fold]
        held_ids = [name for name in ids if folds[name] == fold]
        missing = [name for name in held_ids if not cache_file(samples, name).exists()]
        if not missing:
            print(f"Fold {fold + 1}: all {len(held_ids)} samples cached", flush=True)
            continue
        if not fit_ids or not held_ids:
            raise ValueError("Both person-separated folds must contain images")
        model_path = context["rescore"] / f"fold_{fold}.joblib"
        if not model_path.exists():
            print(f"Training fold {fold + 1}/{refinement.FOLDS} on {len(fit_ids)} images", flush=True)
            refinement.fit_fold(context, fit_ids, model_path)
        models = joblib.load(model_path)
        start = time.perf_counter()
        print(f"Fold {fold + 1}: extracting {len(missing)} samples", flush=True)
        for number, name in enumerate(missing, 1):
            image_file = image_path(context["images"], name)
            image = cv2.imread(str(image_file))
            if image is None:
                raise FileNotFoundError(f"Unreadable image: {image_file}")
            original = refinement.sources_for(context, [name])[0][0]
            row = generate_row(image, context["groups"][name], original, models, choice, vocabulary, first_model)
            path = cache_file(samples, name)
            temporary = path.with_name(path.name + ".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **row)
            temporary.replace(path)
            if number % 50 == 0 or number == len(missing):
                rate = (time.perf_counter() - start) / number
                print(f"Fold {fold + 1}: {number}/{len(missing)}, "
                      f"about {rate * (len(missing) - number) / 60:.0f} min left", flush=True)
        del models
    return samples


def sampled_indices(quality, name):
    rng = np.random.default_rng(int(image_key("rescore:" + name)[:16], 16))
    groups = (quality >= 0.5, (quality >= 0.1) & (quality < 0.5), quality < 0.1)
    return np.concatenate([rng.choice(np.flatnonzero(mask), min(PER_GRADE, int(mask.sum())), replace=False)
                           for mask in groups]).astype(np.int64)


def training_matrix(samples, names):
    choices = []
    for name in names:
        with np.load(cache_file(samples, name), allow_pickle=False) as saved:
            choices.append(sampled_indices(saved["quality"], name))
            width = saved["features"].shape[1]
    if not choices:
        raise ValueError("No training images")
    total = sum(len(indices) for indices in choices)
    matrix = np.empty((total, width), dtype=np.float32)
    quality = np.empty(total, dtype=np.float32)
    deltas = np.empty((total, 4), dtype=np.float32)
    offset = 0
    for name, indices in zip(names, choices):
        with np.load(cache_file(samples, name), allow_pickle=False) as saved:
            end = offset + len(indices)
            matrix[offset:end] = saved["features"][indices]
            quality[offset:end] = saved["quality"][indices]
            deltas[offset:end] = saved["targets"][indices]
            offset = end
    return matrix, quality, deltas


def fit_models(samples, names):
    matrix, quality, deltas = training_matrix(samples, names)
    print(f"Training corrected-box ranker on {len(matrix)} sampled candidates", flush=True)
    ranker = xgboost.XGBRegressor(**improve.XGB_PARAMS).fit(matrix, quality)
    good = quality >= MIN_CORRECTION_IOU
    if good.sum() < 100:
        raise ValueError(f"Only {good.sum()} suitable boxes for second correction")
    print(f"Training second correction on {int(good.sum())} candidates", flush=True)
    models = [HistGradientBoostingRegressor(**improve.BOX_PARAMS).fit(matrix[good], deltas[good, i])
              for i in range(4)]
    return ranker, models


def scored_box(boxes, features, ranker, box_models, strength, fuse, shape):
    scores = ranker.predict(features)
    if strength:
        boxes = first_correction(features, boxes, box_models, strength, shape)
    return final_box(boxes, scores, scores, 1.0, fuse)


def tune(samples, names, ranker, box_models):
    values = {(strength, fuse): [] for strength in STRENGTHS for fuse in FUSE_COUNTS}
    baseline = []
    for name in names:
        with np.load(cache_file(samples, name), allow_pickle=False) as saved:
            features, boxes, truths = saved["features"], saved["boxes"], saved["truths"]
            shape = tuple(saved["shape"])
            baseline.append(float(iou_to(saved["baseline"], truths).max()))
            scores = ranker.predict(features)
            deltas = improve.predict_deltas(box_models, features)
            for strength in STRENGTHS:
                adjusted = boxes if not strength else improve.apply_deltas(boxes, deltas, strength, shape)
                for fuse in FUSE_COUNTS:
                    box = final_box(adjusted, scores, scores, 1.0, fuse)
                    values[(strength, fuse)].append(float(iou_to(np.rint(box), truths).max()))
    if not baseline:
        raise ValueError("No tuning images")
    selected = max(values, key=lambda key: np.mean(values[key]))
    return {"strength": selected[0], "fuse": selected[1],
            "baseline_mean_iou": float(np.mean(baseline)),
            "tuning_mean_iou": float(np.mean(values[selected])),
            "settings": {f"strength={s},fuse={f}": float(np.mean(v))
                         for (s, f), v in values.items()}}


def train(annotations, images, root):
    configure_opencv()
    context = prepare(annotations, images, root)
    output = context["rescore"]
    print("Output:", output, flush=True)
    if (output / "final.joblib").exists():
        print("Already trained", flush=True)
        return output
    ids = context["old_ids"] + context["new_ids"]
    fit_ids, tune_ids = split_by_person(ids, context["people"])
    if not fit_ids or not tune_ids:
        raise ValueError("Need both fitting and person-separated tuning images")
    with threadpool_limits(limits=3):
        samples = extract_training_rows(context)
        ranker, box_models = fit_models(samples, fit_ids)
        choice = tune(samples, tune_ids, ranker, box_models)
        print("Training-person tuning:", json.dumps(choice, indent=2), flush=True)
        del ranker, box_models
        print("Refitting on all 5,000 training images", flush=True)
        ranker, box_models = fit_models(samples, ids)
    temporary = output / "final.joblib.tmp"
    joblib.dump({"signature": context["rescore_signature"], "ranker": ranker,
                 "box_models": box_models, "choice": choice}, temporary)
    temporary.replace(output / "final.joblib")
    atomic_json(output / "tuning.json", choice)
    return output


def predict(image, vocabulary, first_model, baseline, final):
    boxes = np.asarray(selective_search_boxes(image), dtype=np.int32).reshape(-1, 4)
    if not len(boxes):
        raise ValueError("Selective search produced no candidates")
    points, descriptors = sift_image(image)
    words = vocabulary.predict(descriptors) if len(descriptors) else np.empty(0, dtype=np.int32)
    first = proposal_features(image, boxes, points, words)
    scores = first_model.predict(first)
    indices = top_candidates(boxes, scores)
    features = candidate_features(image, boxes, first, scores, indices)
    shortlist = boxes[indices]
    corrected = first_correction(features, shortlist, baseline["box_models"],
                                 baseline["choice"]["strength"], image.shape)
    rescored_boxes, rescored_features = corrected_features(image, corrected, vocabulary, first_model)
    choice = final["choice"]
    result = scored_box(rescored_boxes, rescored_features, final["ranker"], final["box_models"],
                        choice["strength"], choice["fuse"], image.shape)
    return result, boxes, shortlist, rescored_boxes


def validate(annotations, images, root):
    configure_opencv()
    context = prepare(annotations, images, root)
    output = context["rescore"]
    final = joblib.load(output / "final.joblib")
    if final["signature"] != context["rescore_signature"]:
        raise ValueError("Model does not match the baseline or code")
    baseline = joblib.load(context["baseline"])
    artifact = joblib.load(context["first_path"])
    baseline_hash, model_hash = digest(context["baseline"]), digest(output / "final.joblib")
    checkpoint_dir = output / "validation"
    checkpoint_dir.mkdir(exist_ok=True)
    rows = []
    with threadpool_limits(limits=1):
        for number, name in enumerate(context["validation_ids"], 1):
            filename = image_key(name)[:24] + ".json"
            previous = json.loads((context["output"] / "validation" / filename).read_text(encoding="utf-8"))
            if previous["model_hash"] != baseline_hash or previous["row"]["id"] != name:
                raise ValueError(f"Baseline checkpoint mismatch: {name}")
            path = checkpoint_dir / filename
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
                if image is None:
                    raise FileNotFoundError(f"Unreadable image: {image_file}")
                box, boxes, shortlist, corrected = predict(
                    image, artifact["vocabulary"], artifact["models"][FIRST_STAGE], baseline, final)
                truths = np.asarray(boxes_and_quality(image, context["groups"][name], boxes)[0])
                oracle = lambda candidates: float(max(iou_to(truth, candidates).max() for truth in truths))
                row = {"id": name, "user_id": context["people"][name], "method": "rescored",
                       "iou": float(iou_to(np.rint(box), truths).max()),
                       "box": np.rint(box).astype(int).tolist(),
                       "all_oracle": oracle(boxes), "shortlist_oracle": oracle(shortlist),
                       "corrected_oracle": oracle(corrected)}
                atomic_json(path, {"model_hash": model_hash, "row": row})
            rows.extend([dict(previous["row"], method="baseline_5000"), row])
            if number % 10 == 0 or number == len(context["validation_ids"]):
                print(f"Validated {number}/{len(context['validation_ids'])}", flush=True)
    candidates = [row for row in rows if row["method"] == "rescored"]
    report = {"development_set": True, "validation_images": len(candidates),
              "selected_on_training_people": final["choice"],
              "metrics": {method: improve.summarise(np.asarray([r["iou"] for r in rows if r["method"] == method]))
                          for method in ("baseline_5000", "rescored")},
              "rescored_vs_baseline": person_bootstrap(rows, "rescored", "baseline_5000"),
              "candidate_oracle": {
                  key: {"mean_best_iou": float(np.mean([row[key] for row in candidates])),
                        "recall_0_50": float(np.mean([row[key] >= 0.5 for row in candidates])),
                        "recall_0_75": float(np.mean([row[key] >= 0.75 for row in candidates]))}
                  for key in ("all_oracle", "shortlist_oracle", "corrected_oracle")},
              "note": "The reused validation set is for development; confirm on new people."}
    atomic_json(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report
