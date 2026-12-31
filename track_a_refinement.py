"""Train and evaluate a second-stage box refiner without changing the existing models."""
from __future__ import annotations

import json

import cv2
import joblib
import numpy as np
import xgboost
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import track_a_reranker_5000 as larger
import track_a_reranker_improve as improve
from quality_ranking_experiment import boxes_and_quality
from track_a_detector import image_path
from track_a_proposal_oracle import atomic_json, digest, stable_hash
from track_a_ranker_v2 import cache_file, configure_opencv, person_bootstrap
from track_a_reranker import crop_features, final_box, iou_to, person_folds
from track_a_selective_ranker import image_key


FOLDS = 2
MIN_IOU = 0.3
STRENGTH = 0.5
REFINER_PARAMS = dict(improve.BOX_PARAMS, min_samples_leaf=20)


def valid_box(box, shape):
    """Round and clip a box, retaining at least one pixel in each dimension."""
    height, width = shape[:2]
    box = np.rint(box).astype(np.int32)
    box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"Degenerate box after clipping: {box.tolist()}")
    return box


def refinement_features(image, box):
    box = valid_box(box, image.shape)
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box.astype(np.float32)
    geometry = np.array([x1 / width, y1 / height, x2 / width, y2 / height,
                         (x2 - x1) / width, (y2 - y1) / height], dtype=np.float32)
    return np.concatenate([crop_features(image, box), geometry]).astype(np.float32)


def refine(image, box, models):
    box = valid_box(box, image.shape)
    features = refinement_features(image, box)[None, :]
    deltas = improve.predict_deltas(models, features)
    return valid_box(improve.apply_deltas(box[None, :], deltas, STRENGTH, image.shape)[0], image.shape)


def sources_for(context, names):
    old = set(context["old_ids"])
    result = []
    for name in names:
        if name in old:
            sample = cache_file(context["samples"], name)
            mirror = cache_file(context["extras"], name)
        else:
            sample = cache_file(context["new_samples"], name)
            mirror = sample
        if not sample.is_file() or not mirror.is_file():
            raise FileNotFoundError(f"Missing cached training features for {name}: {sample}, {mirror}")
        result.append((sample, mirror))
    return result


def prepare(annotations, images, root):
    context = larger.prepare_5000(annotations, images, root)
    baseline = context["output"] / "final.joblib"
    if not baseline.exists():
        raise FileNotFoundError(f"Run the 5,000-image notebook first: {baseline}")
    signature = stable_hash({"baseline": digest(baseline), "source": digest(__file__),
                             "refiner_params": REFINER_PARAMS, "folds": FOLDS,
                             "strength": STRENGTH})
    context["baseline"] = baseline
    context["refinement_signature"] = signature
    context["refinement"] = context["root"] / "refinement" / signature[:16]
    context["refinement"].mkdir(parents=True, exist_ok=True)
    return context


def fit_fold(context, fit_ids, path):
    sources = sources_for(context, fit_ids)
    matrix, target = larger.training_matrix(sources)
    print(f"Fitting fold ranker on {len(matrix)} candidates", flush=True)
    ranker = xgboost.XGBRegressor(**improve.XGB_PARAMS).fit(matrix, target)
    del matrix, target
    samples = [(name, sample) for name, (sample, _) in zip(fit_ids, sources)]
    matrix, target = larger.box_training_data(samples, context["images"], context["groups"])
    print(f"Fitting fold box correction on {len(matrix)} candidates", flush=True)
    boxes = [HistGradientBoostingRegressor(**improve.BOX_PARAMS).fit(matrix, target[:, i])
             for i in range(4)]
    temporary = path.with_name(path.name + ".tmp")
    joblib.dump({"ranker": ranker, "boxes": boxes}, temporary)
    temporary.replace(path)


def selected_training_box(sample, models, choice, shape):
    with np.load(sample, allow_pickle=False) as saved:
        features, boxes = saved["features"], saved["boxes"]
        first = saved["first"] if "first" in saved else features[:, -3]
    if not len(boxes):
        raise ValueError(f"No candidate boxes in {sample}")
    scores = models["ranker"].predict(features)
    corrected = improve.apply_deltas(boxes, improve.predict_deltas(models["boxes"], features),
                                     choice["strength"], shape)
    return valid_box(final_box(corrected, first, scores, choice["blend"], choice["fuse"]), shape)


def train(annotations, images, root):
    configure_opencv()
    context = prepare(annotations, images, root)
    output = context["refinement"]
    ids = context["old_ids"] + context["new_ids"]
    folds = person_folds(ids, context["people"], folds=FOLDS)
    print("Output:", output, flush=True)
    if (output / "final.joblib").exists():
        print("Already trained", flush=True)
        return output
    records = output / "training_rows"
    records.mkdir(exist_ok=True)
    choice = joblib.load(context["baseline"])["choice"]
    with threadpool_limits(limits=3):
        for fold in range(FOLDS):
            fit_ids = [name for name in ids if folds[name] != fold]
            held_ids = [name for name in ids if folds[name] == fold]
            if not fit_ids or not held_ids:
                raise ValueError("Both person-separated folds must contain images")
            model_path = output / f"fold_{fold}.joblib"
            missing = [name for name in held_ids if not cache_file(records, name).exists()]
            if not missing:
                print(f"Fold {fold + 1}: all {len(held_ids)} rows cached", flush=True)
                continue
            if not model_path.exists():
                print(f"Fold {fold + 1}/{FOLDS}: training on {len(fit_ids)} images", flush=True)
                fit_fold(context, fit_ids, model_path)
            models = joblib.load(model_path)
            for number, name in enumerate(missing, 1):
                image_file = image_path(context["images"], name)
                image = cv2.imread(str(image_file))
                if image is None:
                    raise FileNotFoundError(f"Unreadable image: {image_file}")
                sample = sources_for(context, [name])[0][0]
                box = selected_training_box(sample, models, choice, image.shape)
                truths = np.asarray(boxes_and_quality(image, context["groups"][name], box[None])[0])
                quality = float(iou_to(box, truths).max())
                target = improve.box_deltas(box[None], improve.best_truths(box[None], truths))[0]
                features = refinement_features(image, box)
                path = cache_file(records, name)
                temporary = path.with_name(path.name + ".tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, features=features, target=target, quality=quality)
                temporary.replace(path)
                if number % 100 == 0 or number == len(missing):
                    print(f"Fold {fold + 1}: prepared {number}/{len(missing)} rows", flush=True)
            del models
        rows, targets = [], []
        for name in ids:
            with np.load(cache_file(records, name), allow_pickle=False) as saved:
                if float(saved["quality"]) >= MIN_IOU:
                    rows.append(saved["features"])
                    targets.append(saved["target"])
        if len(rows) < 100:
            raise ValueError(f"Only {len(rows)} usable training boxes; cannot fit the refiner")
        matrix, target = np.stack(rows), np.stack(targets)
        print(f"Fitting final refiner on {len(rows)} out-of-fold boxes", flush=True)
        models = [HistGradientBoostingRegressor(**REFINER_PARAMS).fit(matrix, target[:, i])
                  for i in range(4)]
    temporary = output / "final.joblib.tmp"
    joblib.dump({"signature": context["refinement_signature"], "models": models,
                 "strength": STRENGTH, "training_boxes": len(rows)}, temporary)
    temporary.replace(output / "final.joblib")
    print("Training complete", flush=True)
    return output


def validate(annotations, images, root):
    configure_opencv()
    context = prepare(annotations, images, root)
    output = context["refinement"]
    final = joblib.load(output / "final.joblib")
    if final["signature"] != context["refinement_signature"]:
        raise ValueError("Refiner does not match the baseline or code")
    baseline_hash = digest(context["baseline"])
    old_dir = context["output"] / "validation"
    rows = []
    with threadpool_limits(limits=1):
        for number, name in enumerate(context["validation_ids"], 1):
            path = old_dir / (image_key(name)[:24] + ".json")
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["model_hash"] != baseline_hash:
                raise ValueError(f"Baseline checkpoint does not match model: {name}")
            previous = saved["row"]
            if previous["id"] != name or previous["user_id"] != context["people"][name]:
                raise ValueError(f"Baseline checkpoint identifies the wrong image or person: {name}")
            image_file = image_path(context["images"], name)
            if context["settings"]["validation_images"].get(name) != digest(image_file):
                raise ValueError(f"Validation image has changed: {name}")
            image = cv2.imread(str(image_file))
            if image is None:
                raise FileNotFoundError(f"Unreadable image: {image_file}")
            box = refine(image, previous["box"], final["models"])
            truths = np.asarray(boxes_and_quality(image, context["groups"][name], box[None])[0])
            rows.append(dict(previous, method="baseline_5000"))
            rows.append({"id": name, "user_id": context["people"][name], "method": "refined",
                         "iou": float(iou_to(box, truths).max()), "box": box.tolist()})
            if number % 50 == 0 or number == len(context["validation_ids"]):
                print(f"Validated {number}/{len(context['validation_ids'])}", flush=True)
    report = {
        "development_set": True,
        "validation_images": len(context["validation_ids"]),
        "training_boxes": final["training_boxes"],
        "metrics": {method: improve.summarise(np.asarray([r["iou"] for r in rows if r["method"] == method]))
                    for method in ("baseline_5000", "refined")},
        "refined_vs_baseline": person_bootstrap(rows, "refined", "baseline_5000"),
        "note": "The reused validation set is for development; confirm on new people.",
    }
    atomic_json(output / "summary.json", report)
    atomic_json(output / "predictions.json", rows)
    print(json.dumps(report, indent=2), flush=True)
    return report
