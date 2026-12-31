"""Fit the winning second stage on all 5,000 reference training images.

Run `track_a_reranker_5000.ipynb` (train, validate, export). The method and its
settings are those chosen by `track_a_reranker_improve.py`; only the amount of
training data changes. The first-stage model is unchanged and never saw the
3,000 added images, so it can propose their boxes directly.
"""
from __future__ import annotations

import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import xgboost
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import track_a_reranker_improve as improve
from quality_ranking_experiment import boxes_and_quality
from track_a_detector import image_path
from track_a_proposal_oracle import atomic_json, digest, selective_search_boxes, stable_hash
from track_a_ranker_v2 import cache_file, configure_opencv, person_bootstrap
from track_a_reranker import FIRST_STAGE, candidate_features, crop_features, iou_to, top_candidates
from track_a_selective_ranker import SEED, image_key, proposal_features, save_overlay, sift_image


TOTAL_TRAINING_IMAGES = 5000
ROW_SIZE = crop_features(np.zeros((8, 8, 3), np.uint8), (0, 0, 8, 8)).size + improve.FIRST_SIZE + 3

_LOADED = {}


def mirrored_rows(image, boxes, features, quality):
    """Flipped copies of the rows that are good enough to be used as extra examples."""
    keep = quality >= improve.MIRROR_MIN_IOU
    if not keep.any():
        return features[:0]
    flipped = cv2.flip(image, 1)
    mirrored_boxes = boxes[keep].copy()
    mirrored_boxes[:, [0, 2]] = image.shape[1] - boxes[keep][:, [2, 0]]
    rows = features[keep].copy()
    start = rows.shape[1] - improve.FIRST_SIZE - 3
    rows[:, :start] = [crop_features(flipped, box) for box in mirrored_boxes]
    rows[:, start:start + improve.FIRST_SIZE] = improve.mirror_first_features(
        rows[:, start:start + improve.FIRST_SIZE])
    return rows


def extraction_job(image_file, group, first_path, path):
    configure_opencv()
    if first_path not in _LOADED:
        artifact = joblib.load(first_path)
        _LOADED[first_path] = artifact["vocabulary"], artifact["models"][FIRST_STAGE]
    vocabulary, model = _LOADED[first_path]
    image = cv2.imread(str(image_file))
    if image is None:
        raise FileNotFoundError(f"Unreadable training image: {image_file}")
    with threadpool_limits(limits=1):
        boxes = np.asarray(selective_search_boxes(image), dtype=np.int32).reshape(-1, 4)
        if len(boxes):
            points, descriptors = sift_image(image)
            words = vocabulary.predict(descriptors) if len(descriptors) else np.empty(0, dtype=np.int32)
            first = proposal_features(image, boxes, points, words)
            scores = model.predict(first)
            indices = top_candidates(boxes, scores)
            features = candidate_features(image, boxes, first, scores, indices)
            boxes = boxes[indices]
            quality = boxes_and_quality(image, group, boxes)[1].astype(np.float32)
        else:
            features = np.empty((0, ROW_SIZE), dtype=np.float32)
            quality = np.empty(0, dtype=np.float32)
        mirrored = mirrored_rows(image, boxes, features, quality)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, features=features, boxes=boxes, quality=quality, mirrored=mirrored)
    temporary.replace(path)


def training_matrix(sources):
    """Stack candidate rows and their mirrored copies.

    `sources` lists (sample file, file holding `mirrored`). The second file is
    either the sample itself (only good rows stored) or an `extras` file from the
    improvement run (all rows stored, so the good ones are selected here).
    """
    qualities = []
    for sample, _ in sources:
        with np.load(sample, allow_pickle=False) as saved:
            qualities.append(saved["quality"])
    total = sum(len(q) + int((q >= improve.MIRROR_MIN_IOU).sum()) for q in qualities)
    matrix = np.empty((total, ROW_SIZE), dtype=np.float32)
    target = np.empty(total, dtype=np.float32)
    filled = 0
    for (sample, mirror_file), quality in zip(sources, qualities):
        keep = quality >= improve.MIRROR_MIN_IOU
        with np.load(sample, allow_pickle=False) as saved, np.load(mirror_file, allow_pickle=False) as extra:
            mirrored = extra["mirrored"]
            if mirror_file != sample:
                mirrored = mirrored[keep]
            for rows, values in ((saved["features"], quality), (mirrored, quality[keep])):
                matrix[filled:filled + len(rows)] = rows
                target[filled:filled + len(rows)] = values
                filled += len(rows)
    return matrix, target


def box_training_data(samples, images, groups):
    rows, targets = [], []
    for name, sample in samples:
        with np.load(sample, allow_pickle=False) as saved:
            keep = saved["quality"] >= improve.CORRECT_MIN_IOU
            if not keep.any():
                continue
            features, boxes = saved["features"][keep], saved["boxes"][keep]
        image = cv2.imread(str(image_path(images, name)))
        truths = np.asarray(boxes_and_quality(image, groups[name], boxes)[0])
        rows.append(features)
        targets.append(improve.box_deltas(boxes, improve.best_truths(boxes, truths)))
    return np.concatenate(rows), np.concatenate(targets)


def additional_ids(people, used, validation_ids, count):
    """A fixed random draw of unused images from people who are not in validation."""
    excluded, used = {people[name] for name in validation_ids}, set(used)
    free = sorted(name for name, person in people.items() if person not in excluded and name not in used)
    if len(free) < count:
        raise ValueError(f"Only {len(free)} additional training images are available")
    return random.Random(SEED).sample(free, count)


def prepare_5000(annotations, images, root):
    context = improve.prepare_improve(annotations, images, root)
    previous = context["improve"] / "final.joblib"
    if not previous.exists():
        raise FileNotFoundError(f"Run track_a_reranker_improve.ipynb first: {previous}")
    saved = joblib.load(previous)
    choice = saved["choice"]
    if choice["colour"] or not choice["mirrored"] or choice["learners"] != ["xgboost"]:
        raise ValueError(f"This module only supports mirrored XGBoost without colour HOG: {choice}")
    old = context["training_ids"]
    table = pd.read_csv(annotations, dtype={"image_id": str, "user_id": str})
    people = dict(table.drop_duplicates("image_id")[["image_id", "user_id"]].itertuples(index=False))
    context["people"] = people
    added = additional_ids(people, old, context["validation_ids"], TOTAL_TRAINING_IMAGES - len(old))
    ids = old + added
    if {people[n] for n in ids} & {people[n] for n in context["validation_ids"]}:
        raise ValueError("Training and validation people overlap")
    wanted = set(ids) | set(context["validation_ids"])
    context["groups"] = {name: group for name, group in
                         table[table.image_id.isin(wanted)].groupby("image_id", sort=False)}
    work = context["root"] / "reranker_5000" / context["signature"][:16]
    signature = stable_hash({"improve": context["improve_signature"], "source": digest(__file__),
                             "ids": ids})
    context.update(previous=previous, choice=choice, old_ids=old, new_ids=added,
                   new_samples=work / "samples", output=work / signature[:16], output_signature=signature)
    context["new_samples"].mkdir(parents=True, exist_ok=True)
    context["output"].mkdir(parents=True, exist_ok=True)
    return context


def train(annotations, images, root, workers=2):
    configure_opencv()
    context = prepare_5000(annotations, images, root)
    output, choice, new_ids = context["output"], context["choice"], context["new_ids"]
    print("Output:", output, flush=True)
    if (output / "final.joblib").exists():
        print("Already trained", flush=True)
        return output
    jobs = [(image_path(context["images"], name), context["groups"][name], context["first_path"],
             cache_file(context["new_samples"], name))
            for name in new_ids if not cache_file(context["new_samples"], name).exists()]
    print(f"Added images: {len(new_ids) - len(jobs)} cached, {len(jobs)} to extract", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        try:
            futures = [pool.submit(extraction_job, *job) for job in jobs]
            for number, future in enumerate(as_completed(futures), 1):
                future.result()
                if number % 25 == 0 or number == len(jobs):
                    rate = (time.perf_counter() - started) / number
                    print(f"Extracted {number}/{len(jobs)} ({rate:.1f} s/image, "
                          f"about {rate * (len(jobs) - number) / 60:.0f} min left)", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    old = [(name, cache_file(context["samples"], name)) for name in context["old_ids"]]
    new = [(name, cache_file(context["new_samples"], name)) for name in new_ids]
    sources = ([(sample, cache_file(context["extras"], name)) for name, sample in old]
               + [(sample, sample) for _, sample in new])
    with threadpool_limits(limits=3):
        matrix, target = training_matrix(sources)
        print(f"Fitting XGBoost on {len(matrix)} boxes (this takes a while)", flush=True)
        model = xgboost.XGBRegressor(**improve.XGB_PARAMS).fit(matrix, target)
        del matrix, target
        box_models = None
        if choice["strength"]:
            matrix, target = box_training_data(old + new, context["images"], context["groups"])
            print(f"Fitting box correction on {len(matrix)} good boxes", flush=True)
            box_models = [HistGradientBoostingRegressor(**improve.BOX_PARAMS).fit(matrix, target[:, i])
                          for i in range(4)]
    temporary = output / "final.joblib.tmp"
    joblib.dump({"signature": context["output_signature"], "choice": choice, "models": [model],
                 "box_models": box_models}, temporary)
    temporary.replace(output / "final.joblib")
    print("Training complete", flush=True)
    return output


def validate(annotations, images, root):
    configure_opencv()
    context = prepare_5000(annotations, images, root)
    output = context["output"]
    final = joblib.load(output / "final.joblib")
    if final["signature"] != context["output_signature"]:
        raise ValueError("Model was trained with different code or inputs")
    artifact = joblib.load(context["first_path"])
    previous_hash, model_hash = digest(context["previous"]), digest(output / "final.joblib")
    checkpoints, overlays = output / "validation", output / "overlays"
    checkpoints.mkdir(exist_ok=True)
    overlays.mkdir(exist_ok=True)
    ids = context["validation_ids"]
    rows = []
    with threadpool_limits(limits=1):
        for number, name in enumerate(ids, 1):
            key = image_key(name)[:24] + ".json"
            baseline = json.loads((context["improve"] / "validation" / key).read_text(encoding="utf-8"))
            if baseline["model_hash"] != previous_hash:
                raise ValueError(f"Earlier result belongs to another model: {name}")
            previous = baseline["row"]
            path = checkpoints / key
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
                box, shortlist = improve.predict(image, artifact["vocabulary"],
                                                 artifact["models"][FIRST_STAGE], final)
                elapsed = time.perf_counter() - started
                truths = boxes_and_quality(image, context["groups"][name], shortlist)[0]
                box = np.rint(box).astype(int)
                row = {"id": name, "user_id": context["people"][name], "method": "trained_5000",
                       "iou": float(iou_to(box, np.asarray(truths)).max()), "seconds": elapsed,
                       "box": box.tolist()}
                if number <= 20:
                    # Left panel: new model. Right panel: model trained on 2,000 images.
                    save_overlay(image, truths, row["box"], previous["box"], overlays / f"{number:03d}.jpg")
                atomic_json(path, {"model_hash": model_hash, "row": row})
            rows.append(row)
            rows.append(dict(previous, method="trained_2000"))
            if number % 10 == 0 or number == len(ids):
                print(f"Validated {number}/{len(ids)}", flush=True)
    report = {
        "development_set": True, "validation_images": len(ids),
        "metrics": {method: improve.summarise(np.asarray([r["iou"] for r in rows if r["method"] == method]))
                    for method in ("trained_2000", "trained_5000")},
        "gain": person_bootstrap(rows, "trained_5000", "trained_2000"),
    }
    atomic_json(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def export(annotations, images, root, folder="kaggle_5000"):
    """Write the model file read by `track_a_kaggle_submission.ipynb`, if it won."""
    context = prepare_5000(annotations, images, root)
    output = context["output"]
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if report["gain"]["ci95"][0] <= 0:
        print("No reliable improvement over the 2,000-image model; keep submitting that one.")
        return None
    final = joblib.load(output / "final.joblib")
    artifact = joblib.load(context["first_path"])
    for model in final["box_models"] or []:
        model.__dict__.pop("_feature_subsample_rng", None)  # Not loadable across NumPy versions.
    choice = final["choice"]
    path = Path(folder) / "track_a_improved_model.joblib"
    path.parent.mkdir(exist_ok=True)
    joblib.dump({"variant": "improved_v1", "vocabulary": artifact["vocabulary"],
                 "model": artifact["models"][FIRST_STAGE],
                 "second_xgboost": bytes(final["models"][0].get_booster().save_raw("ubj")),
                 "box_models": final["box_models"], "blend": choice["blend"], "fuse": choice["fuse"],
                 "strength": choice["strength"]}, path, compress=3)
    print(f"Upload this to Kaggle: {path.resolve()} ({path.stat().st_size / 1e6:.1f} MB)")
    return path
