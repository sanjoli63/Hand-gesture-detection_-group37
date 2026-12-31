"""Selective-search hand ranker: LambdaRank vs regression on a 2,000-image training cache.

The notebook's `ranker_v2` mode calls `train` (resumable) and then `validate`.
Training alone can also be run with `python track_a_ranker_v2.py --workers 2`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from quality_ranking_experiment import boxes_and_quality
from track_a_detector import DEFAULT_DATA_ROOT, image_path
from track_a_proposal_oracle import MAX_SIDE, REFERENCE, atomic_json, baseline_values, digest, stable_hash
from track_a_selective_ranker import (
    DESCRIPTORS_PER_IMAGE, MAX_KEYPOINTS, MODEL_PARAMS, SEED, WORDS, image_key, proposal_features,
    report_metrics, save_overlay, selective_search_boxes, sift_image,
)


# Bump only when extraction changes; this file is deliberately not hashed so that
# model code can be edited without mining the images again.
CACHE_VERSION = 1
TRAINING_IMAGES = 2000
TUNE_FRACTION = .2
SAMPLE_SIZES = (16, 48)
VARIANTS = tuple((kind, size) for kind in ("regressor", "lambdarank") for size in SAMPLE_SIZES)
RANKER_PARAMS = {"objective": "rank:ndcg", "n_estimators": 300, "max_depth": 6, "learning_rate": .05,
                 "min_child_weight": 5, "subsample": .8, "colsample_bytree": .8, "reg_lambda": 5.,
                 "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 8,
                 "tree_method": "hist", "random_state": SEED, "n_jobs": 1}
PREVIOUS = "previous_quality_combined"


def long_path(path):
    text = str(Path(path).resolve())
    if sys.platform == "win32" and not text.startswith("\\\\"):
        text = "\\\\?\\" + text
    return Path(text)


def configure_opencv():
    cv2.setNumThreads(1)
    cv2.setUseOptimized(False)
    if cv2.useOptimized():
        raise RuntimeError("Could not disable the OpenCV optimized backend")


def variant_name(kind, size):
    return f"{kind}_{size}_per_grade"


def sample_grades(quality, overlaps, image_id, sizes=SAMPLE_SIZES):
    """Nested stratified samples, so a smaller sample is a subset of a larger one."""
    seed = int.from_bytes(hashlib.sha256(f"{SEED}:{image_id}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    bins = [rng.permutation(np.flatnonzero(mask)) for mask in
            (quality >= .5, (quality >= .1) & (quality < .5), ~overlaps)]
    return {size: np.concatenate([indices[:size] for indices in bins]).astype(np.int64) for size in sizes}


def split_by_person(image_ids, people):
    """Hold out whole training people for model selection."""
    names = sorted(set(people[name] for name in image_ids))
    random.Random(SEED).shuffle(names)
    tune_people, count = set(), 0
    for person in names:
        if count >= TUNE_FRACTION * len(image_ids):
            break
        tune_people.add(person)
        count += sum(people[name] == person for name in image_ids)
    return ([name for name in image_ids if people[name] not in tune_people],
            [name for name in image_ids if people[name] in tune_people])


def load_context(annotations, images, root):
    annotations, images, root = Path(annotations), Path(images), long_path(root)
    reference = root / "xgb_experiments" / REFERENCE
    settings = json.loads((reference / "settings.json").read_text(encoding="utf-8"))
    if stable_hash(settings) != REFERENCE:
        raise ValueError("Reference settings do not match their signature")
    old_dir = root / "experiments" / settings["reference"]
    old = json.loads((old_dir / "settings.json").read_text(encoding="utf-8"))
    if stable_hash(old) != settings["reference"] or digest(annotations) != old["annotations"]:
        raise ValueError("Reference settings or annotations have changed")
    table = pd.read_csv(annotations, dtype={"image_id": str, "user_id": str})
    people = dict(table.drop_duplicates("image_id")[["image_id", "user_id"]].itertuples(index=False))
    training_ids, validation_ids = settings["training_ids"], settings["validation_ids"]
    if len(training_ids) < TRAINING_IMAGES or len(validation_ids) != 400:
        raise ValueError("Reference manifest does not contain the expected images")
    training_ids = training_ids[:TRAINING_IMAGES]
    if {people[n] for n in training_ids} & {people[n] for n in validation_ids}:
        raise ValueError("Training and validation people overlap")
    wanted = set(training_ids) | set(validation_ids)
    groups = {name: group for name, group in table[table.image_id.isin(wanted)].groupby("image_id", sort=False)}
    here = Path(__file__)
    extraction = {
        "version": CACHE_VERSION, "annotations": digest(annotations), "max_side": MAX_SIDE,
        "keypoints": MAX_KEYPOINTS, "opencv": cv2.__version__, "numpy": np.__version__,
        "source": {name: digest(here.with_name(name)) for name in
                   ("track_a_selective_ranker.py", "track_a_proposal_oracle.py",
                    "quality_ranking_experiment.py", "track_a_detector.py")},
    }
    return {"images": images, "root": root, "reference": reference, "settings": settings,
            "people": people, "groups": groups, "training_ids": training_ids,
            "validation_ids": validation_ids, "cache_key": stable_hash(extraction)}


def cache_file(cache_dir, image_id):
    return cache_dir / (image_key(image_id)[:24] + ".npz")


def mine_image(image_id, group, image_file, path, key):
    configure_opencv()
    image = cv2.imread(str(image_file))
    if image is None:
        raise FileNotFoundError(f"Unreadable training image: {image_file}")
    boxes = np.asarray(selective_search_boxes(image), dtype=np.int32).reshape(-1, 4)
    if not len(boxes):
        raise ValueError(f"Selective search produced no candidates: {image_id}")
    _, quality, overlaps = boxes_and_quality(image, group, boxes)
    points, descriptors = sift_image(image)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, key=key, image_id=image_id, image_hash=digest(image_file),
                            boxes=boxes, quality=quality.astype(np.float32), overlaps=overlaps,
                            points=points, descriptors=descriptors.astype(np.uint8))
    temporary.replace(path)


def load_cached(path, key, image_id):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["key"]) != key or str(saved["image_id"]) != image_id:
            raise ValueError(f"Training cache provenance mismatch: {path}")
        sample = {name: saved[name] for name in ("boxes", "quality", "overlaps", "points", "descriptors")}
        sample["image_hash"] = str(saved["image_hash"])
    sample["descriptors"] = sample["descriptors"].astype(np.float32)
    return sample


def mine(context, image_ids, cache_dir, workers):
    missing = [name for name in image_ids if not cache_file(cache_dir, name).exists()]
    print(f"Cached {len(image_ids) - len(missing)}/{len(image_ids)}; mining {len(missing)}", flush=True)
    if not missing:
        return
    jobs = [(name, context["groups"][name], image_path(context["images"], name),
             cache_file(cache_dir, name), context["cache_key"]) for name in missing]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        try:
            futures = [pool.submit(mine_image, *job) for job in jobs]
            for number, future in enumerate(as_completed(futures), 1):
                future.result()
                if number % 10 == 0 or number == len(jobs):
                    rate = (time.perf_counter() - started) / number
                    print(f"Mined {number}/{len(jobs)} ({rate:.1f} s/image, "
                          f"about {rate * (len(jobs) - number) / 60:.0f} min left)", flush=True)
        except BaseException:
            # Otherwise interrupting the notebook waits for every queued image.
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def features_for(context, cache_dir, name, vocabulary, indices=None):
    sample = load_cached(cache_file(cache_dir, name), context["cache_key"], name)
    image_file = image_path(context["images"], name)
    if digest(image_file) != sample["image_hash"]:
        raise ValueError(f"Training image changed since mining: {name}")
    words = (vocabulary.predict(sample["descriptors"]) if len(sample["descriptors"])
             else np.empty(0, dtype=np.int32))
    boxes = sample["boxes"] if indices is None else sample["boxes"][indices]
    quality = sample["quality"] if indices is None else sample["quality"][indices]
    return proposal_features(cv2.imread(str(image_file)), boxes, sample["points"], words), quality


def fit_variants(context, cache_dir, image_ids):
    descriptors = []
    for name in image_ids:
        values = load_cached(cache_file(cache_dir, name), context["cache_key"], name)["descriptors"]
        if len(values):
            rng = np.random.default_rng(int(image_key("vocab:" + name)[:16], 16))
            descriptors.append(values[rng.choice(len(values), min(len(values), DESCRIPTORS_PER_IMAGE),
                                                 replace=False)])
    print("Fitting SIFT vocabulary", flush=True)
    vocabulary = MiniBatchKMeans(n_clusters=WORDS, random_state=SEED, n_init=3, batch_size=4096)
    vocabulary.fit(np.concatenate(descriptors))
    del descriptors

    largest = max(SAMPLE_SIZES)
    matrices, targets, masks = [], [], {size: [] for size in SAMPLE_SIZES}
    for number, name in enumerate(image_ids, 1):
        sample = load_cached(cache_file(cache_dir, name), context["cache_key"], name)
        chosen = sample_grades(sample["quality"], sample["overlaps"], name)
        features, quality = features_for(context, cache_dir, name, vocabulary, chosen[largest])
        matrices.append(features)
        targets.append(quality)
        for size in SAMPLE_SIZES:
            masks[size].append(np.isin(chosen[largest], chosen[size]))
        if number % 100 == 0 or number == len(image_ids):
            print(f"Training features {number}/{len(image_ids)}", flush=True)
    lengths = [len(part) for part in targets]
    matrix, target = np.concatenate(matrices), np.concatenate(targets)
    del matrices
    query = np.repeat(np.arange(len(lengths)), lengths)

    models = {}
    for kind, size in VARIANTS:
        keep = np.concatenate(masks[size])
        print(f"Fitting {variant_name(kind, size)} on {int(keep.sum())} candidates", flush=True)
        if kind == "regressor":
            model = HistGradientBoostingRegressor(**MODEL_PARAMS)
            model.fit(matrix[keep], target[keep])
        else:
            model = xgboost.XGBRanker(**RANKER_PARAMS)
            # NDCG needs integer relevance grades; 0..10 keeps IoU resolution.
            model.fit(matrix[keep], np.floor(target[keep] * 10).astype(np.int32), qid=query[keep])
        models[variant_name(kind, size)] = model
    return vocabulary, models


def choose(model, features):
    scores = np.asarray(model.predict(features))
    if scores.shape != (len(features),) or not np.isfinite(scores).all():
        raise ValueError("Invalid ranking predictions")
    return int(np.argmax(scores))


def model_directory(context):
    config = {"cache": context["cache_key"], "training_ids": context["training_ids"],
              "tune_fraction": TUNE_FRACTION, "sample_sizes": SAMPLE_SIZES,
              "regressor": MODEL_PARAMS, "ranker": RANKER_PARAMS, "words": WORDS,
              "sklearn": sklearn.__version__, "xgboost": xgboost.__version__}
    signature = stable_hash(config)
    # Short names keep paths within reach of tools limited to 260 characters.
    return context["root"] / "ranker_v2" / signature[:16], signature


def train(annotations, images, root, workers=2, limit=None):
    configure_opencv()
    context = load_context(annotations, images, root)
    if limit:
        context["training_ids"] = context["training_ids"][:limit]
    ids = context["training_ids"]
    cache_dir = context["root"] / "ranker_v2" / ("cache_" + context["cache_key"][:16])
    output, signature = model_directory(context)
    cache_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    print("Training cache:", cache_dir, "\nModel output:", output, flush=True)
    if (output / "models.joblib").exists():
        print("Models are already trained", flush=True)
        return output
    mine(context, ids, cache_dir, workers)
    fit_ids, tune_ids = split_by_person(ids, context["people"])
    with threadpool_limits(limits=1):
        print(f"Model selection: fit on {len(fit_ids)}, tune on {len(tune_ids)} other training-people images",
              flush=True)
        vocabulary, models = fit_variants(context, cache_dir, fit_ids)
        scores = {name: [] for name in models}
        for number, name in enumerate(tune_ids, 1):
            features, quality = features_for(context, cache_dir, name, vocabulary)
            for variant, model in models.items():
                scores[variant].append(float(quality[choose(model, features)]))
            if number % 50 == 0 or number == len(tune_ids):
                print(f"Tuning {number}/{len(tune_ids)}", flush=True)
        tuning = {variant: {"mean_iou": float(np.mean(values)),
                            "iou_ge_0_50": float(np.mean(np.asarray(values) >= .5))}
                  for variant, values in scores.items()}
        selected = max(tuning, key=lambda variant: tuning[variant]["mean_iou"])
        print("Tuning results:", json.dumps(tuning, indent=2), "\nSelected:", selected, flush=True)
        print(f"Refitting on all {len(ids)} training images", flush=True)
        vocabulary, models = fit_variants(context, cache_dir, ids)
    temporary = output / "models.joblib.tmp"
    joblib.dump({"signature": signature, "vocabulary": vocabulary, "models": models,
                 "selected": selected, "tuning": tuning, "training_ids": ids}, temporary)
    temporary.replace(output / "models.joblib")
    atomic_json(output / "tuning.json", {"selected": selected, "tuning": tuning, "training_images": len(ids)})
    print("Training complete:", output / "models.joblib", flush=True)
    return output


def person_bootstrap(rows, method, baseline, draws=10000):
    """Mean paired IoU gain and its 95% interval, resampling whole people."""
    reference = {row["id"]: row["iou"] for row in rows if row["method"] == baseline}
    gains = {}
    for row in rows:
        if row["method"] == method:
            gains.setdefault(row["user_id"], []).append(row["iou"] - reference[row["id"]])
    totals = np.asarray([sum(values) for values in gains.values()])
    counts = np.asarray([len(values) for values in gains.values()])
    picks = np.random.default_rng(SEED).integers(0, len(totals), (draws, len(totals)))
    means = totals[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean_iou_gain": float(totals.sum() / counts.sum()), "ci95": [float(low), float(high)]}


def validate(annotations, images, root, limit=None, training_limit=None):
    configure_opencv()
    context = load_context(annotations, images, root)
    if training_limit:
        context["training_ids"] = context["training_ids"][:training_limit]
    output, signature = model_directory(context)
    model_path = output / "models.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Run `train` first: {model_path}")
    artifact = joblib.load(model_path)
    if artifact.get("signature") != signature or artifact.get("training_ids") != context["training_ids"]:
        raise ValueError(f"Incompatible model: {model_path}")
    model_hash = digest(model_path)
    reference, settings = context["reference"], context["settings"]
    baseline_hash = digest(reference / "xgb_ranker.joblib")
    checkpoints, overlays = output / "validation", output / "overlays"
    checkpoints.mkdir(exist_ok=True)
    overlays.mkdir(exist_ok=True)
    ids = context["validation_ids"][:limit]
    selected = artifact["selected"]
    rows = []
    with threadpool_limits(limits=1):
        for number, name in enumerate(ids, 1):
            image_file = image_path(context["images"], name)
            image_hash = digest(image_file)
            if settings["validation_images"].get(name) != image_hash:
                raise ValueError(f"Validation image has changed: {name}")
            path = checkpoints / (image_key(name)[:24] + ".json")
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved["model_hash"] != model_hash or saved["image_hash"] != image_hash:
                    raise ValueError(f"Validation checkpoint mismatch: {name}")
                rows.extend(saved["rows"])
                continue
            user = context["people"][name]
            old = json.loads((reference / "validation_cache" / (image_key(name) + ".json")).read_text(encoding="utf-8"))
            baseline_values(old, name, image_hash, REFERENCE, baseline_hash, user)
            old_row = next(row for row in old["rows"] if row["method"] == "quality_hist_gradient_combined")
            image = cv2.imread(str(image_file))
            if image is None:
                raise FileNotFoundError(f"Unreadable validation image: {image_file}")
            started = time.perf_counter()
            boxes = np.asarray(selective_search_boxes(image), dtype=np.int32).reshape(-1, 4)
            if not len(boxes):
                raise ValueError(f"Selective search produced no candidates: {name}")
            points, descriptors = sift_image(image)
            words = (artifact["vocabulary"].predict(descriptors) if len(descriptors)
                     else np.empty(0, dtype=np.int32))
            features = proposal_features(image, boxes, points, words)
            chosen = {variant: choose(model, features) for variant, model in artifact["models"].items()}
            elapsed = time.perf_counter() - started
            truths, quality, overlap = boxes_and_quality(image, context["groups"][name], boxes)
            result = [{"id": name, "user_id": user, "method": variant, "iou": float(quality[index]),
                       "oracle_iou": float(quality.max()), "overlaps_hand": bool(overlap[index]),
                       "seconds": elapsed, "box": boxes[index].tolist()} for variant, index in chosen.items()]
            previous_box = [old_row[key] for key in ("x1", "y1", "x2", "y2")]
            result.append({"id": name, "user_id": user, "method": PREVIOUS, "iou": old_row["iou"],
                           "oracle_iou": old_row["top_oracle_iou"], "overlaps_hand": old_row["overlaps_hand"],
                           "seconds": old_row["seconds"], "box": previous_box})
            if number <= 20:
                save_overlay(image, truths, boxes[chosen[selected]].tolist(), previous_box,
                             overlays / f"{number:03d}.jpg")
            atomic_json(path, {"model_hash": model_hash, "image_hash": image_hash, "rows": result})
            rows.extend(result)
            print(f"Validated {number}/{len(ids)}", flush=True)
    pd.DataFrame(rows).to_csv(output / "predictions.csv", index=False)
    report = {
        "signature": signature, "development_set": True, "training_images": len(context["training_ids"]),
        "validation_images": len(ids), "selected_on_training_people": selected,
        "training_people_tuning": artifact["tuning"],
        "metrics": {method: report_metrics(rows, method) for method in (PREVIOUS, *artifact["models"])},
        "selected_vs_previous": person_bootstrap(rows, selected, PREVIOUS),
    }
    atomic_json(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("track_a_chunks_sklearn172_auto"))
    parser.add_argument("--annotations", type=Path, default=DEFAULT_DATA_ROOT / "train.csv")
    parser.add_argument("--images", type=Path, default=DEFAULT_DATA_ROOT / "photos" / "train")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Smoke test with the first N training images")
    args = parser.parse_args()
    train(args.annotations, args.images, args.root, args.workers, args.limit)


if __name__ == "__main__":
    main()
