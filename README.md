# Hand Gesture Detection Project

## Experiment history and recorded scores

This section summarizes the techniques tried so far and scores recorded in
project outputs or the experiment chat history. Track A is evaluated with mean box
IoU; Track B uses 15-class macro-F1. Internal validation, oracle proposal
coverage, and Kaggle leaderboard scores are different measurements and are
labelled separately below.

### Track A — hand-box detection

| Stage / technique | Data and score | Notes |
|---|---|---|
| Early rich classical detector (HOG, LBP, colour, edges, gradient features) | Mean IoU **0.0883**, IoU ≥ 0.50 **7.5%**, IoU ≥ 0.75 **2.5%** | Approximate early baseline from `PROJECT_CONTEXT.md`; split details are not recorded there. |
| Small classical colour/morphology experiments (HSV threshold, HSV morphology, YCrCb morphology, combined morphology) | Mean IoU **0.0240 / 0.0098 / 0.0000 / 0.0098** | 50-image pilot only; not competitive with the learned detector. |
| Person-disjoint HOG + Linear SVM | Mean IoU **0.0825**, IoU ≥ 0.50 **5.6%**, IoU ≥ 0.75 **1.4%** | 500 held-out images; reproducible fixed-seed baseline. |
| SVM proposals + box regression | Mean IoU **0.0842** | Same 500-image comparison; only a small gain over SVM alone. |
| Hard-negative classifier, top-100 SVM windows | Mean IoU **0.1151** | Same 500 held-out images. |
| Hard-negative classifier + box regression | Mean IoU **0.1179**, IoU ≥ 0.50 **8.8%** | Best in that 500-image classical classifier comparison. |
| Candidate proposal study: colour contours / edge contours / stride-80 windows / stride-40 dense windows / selective search | Oracle mean best IoU **0.0886 / 0.1964 / 0.6106 / 0.7144 / 0.7354**; recall at IoU 0.50 **4.4% / 6.4% / 83.0% / 96.6% / 91.8%** | Candidate-pool upper bounds, **not detector scores**. IoU 0.75 recall was 1.6% / 1.0% / 11.8% / 41.2% / 53.0%. |
| Frozen-SVM quality ranker (SVM / quality-only / combined score) | Mean IoU **0.0951 / 0.0963 / 0.1089** | Separate 500-image experiment. The original SVM's training-person provenance was not recorded; winner was selected on this same validation set. |
| Selective-search ranker v2: regression, 16 or 48 examples per IoU grade | Mean IoU **0.2592 / 0.2699** | 2,000 training images and 400 development images; 48-per-grade regression was selected. Candidate recall was 90.0% at IoU 0.50 and 53.0% at 0.75. |
| Selective-search ranker v2: LambdaRank, 16 or 48 per grade | Mean IoU **0.2246 / 0.2431** | Same 400-image development comparison; below the 48-per-grade regression result. |
| Previous quality-combined system in the ranker-v2 comparison | Mean IoU **0.2033** | Same 400 development images; selected regressor gained 0.0665 mean IoU (95% interval 0.0315–0.1024). |
| 5,000-image corrected-box re-score pipeline | Mean IoU **0.5663**, IoU ≥ 0.50 **68.25%**, IoU ≥ 0.75 **41.0%** | 400-image development set. |
| Stacked localisation cascade (100-box shortlist, jitter, strength 1.0, fuse 10) | Mean IoU **0.6673**, IoU ≥ 0.50 **81.5%**, IoU ≥ 0.75 **52.75%** | Same 400 development images; +0.1010 mean IoU vs re-score (95% interval +0.0787 to +0.1231). This is the best recorded internal Track A result, not an independent final test. |
| Kaggle Version 1 — early detector | Score **0.06264** | Public leaderboard screenshot. Likely the original HOG/LinearSVC sliding-window baseline; the screenshot does not identify the exact notebook/settings. |
| Kaggle Version 10 — SVM + hard negatives + box regression | Score **0.12157** | Public leaderboard screenshot. This is the score previously reported for the person-disjoint HOG SVM pipeline with a hard-negative classifier and box regressor over top candidates. |
| Kaggle Version 12 — classic detector iteration | Score **0.15780** | Public leaderboard screenshot. The exact code/configuration change from Version 10 is not recorded. |
| 5,000-image submission | Score **0.19884** | Public leaderboard screenshot labels it “trained on 5000 images”; the exact model variant/settings for this particular CSV are not recorded. |
| Kaggle Version 15 — second-stage re-ranker | Score **0.46575** | User confirmed this was the re-ranker submission. It re-scores the top 50 `regressor_48_per_grade` boxes using HOG, colour/skin, edge and surrounding-area features. |
| Kaggle Version 16 — improved 2,000-image model, best recorded | Score **0.53285** | User confirmed this was the 2,000-image trained model. The improved re-ranker experiment selected mirrored examples, an XGBoost learner and box correction. This is **not** the later 5,000-image re-score/cascade submission. |

The Kaggle scores above are user-reported and are not directly comparable with
the internal validation IoUs. The current best public Track A score is
**0.53285** (Version 16). The screenshot's generic 5,000-image row cannot be
reliably tied to the later validation-tested re-score/cascade pipeline, so its
exact technique remains unconfirmed. The cascade's 400-image set has been used
during development/model selection, so its result should not be treated as an
unbiased final estimate. The
`cascade_pool_oracle` mean IoU of 0.8156 is also only an oracle upper bound: it
uses the candidate pool and is not the cascade prediction score.

### Track B — gesture classification

The implemented workflow uses the supplied crop recipe (10% margin, square
padding, Lanczos resize), a person-disjoint split, and 15-class macro-F1. The
models and score history recorded in the Track B chat are:

| Stage | Technique / change | Score |
|---|---|---:|
| Local crop-recipe check | Small local run with the supplied Track B crop recipe; macro-F1 | **0.849** |
| Kaggle submission Version 2 | Initial classical pixel/HOG feature + SVM pipeline | **0.95133** |
| Kaggle submission Version 3 | Tuned SVM comparisons and increased training data (notebook expanded to up to 20,000 crops) | **0.95698** |
| Kaggle submission Version 4 | Expanded training data to 30,000; `C=20` was the selected candidate | **0.96095** |
| Kaggle submission Version 5 — best recorded | Later notebook version, after adding 40,000- and 50,000-crop comparisons | **0.96996** |

The 0.849 figure is a local validation macro-F1, while the four higher values
are Kaggle leaderboard scores and should not be compared as if they came from
the same split. The **0.96996** result is from the latest screenshot and is the
best recorded Track B leaderboard score. The exact selected training size and
SVM setting for that submission are not visible in the screenshot. The earlier
0.883 local result used the wrong crop method and was explicitly superseded;
it is not included. Kaggle scores above are user-reported.

## 1. Install dependencies

Open PowerShell in this folder:

```powershell
cd C:\Users\hp\Downloads\Hand_Gesture_Detection_Project
python -m pip install -r requirements_track_a.txt
```

## 2. Configure Kaggle authentication once

Do not paste the API token into Python source code or commit it to this project.

1. Log in to Kaggle and open <https://www.kaggle.com/settings/api>.
2. Generate a new API token. If an old token was exposed, revoke it first.
3. Save the new token persistently from PowerShell:

```powershell
$token = Read-Host "Paste your new Kaggle API token"
$kaggleDir = Join-Path $env:USERPROFILE ".kaggle"
New-Item -ItemType Directory -Force $kaggleDir | Out-Null
Set-Content -Path (Join-Path $kaggleDir "access_token") -Value $token -NoNewline
Remove-Variable token
```

The token is saved at:

```text
C:\Users\hp\.kaggle\access_token
```

This avoids authenticating every time. Do not upload or share this file.

## 3. Verify authentication

```powershell
python authenticate.py
```

Expected output:

```text
Authenticated as: your_kaggle_username
```

If Kaggle returns an access error, open both competition pages in a browser and accept their rules before downloading.

## 4. Download the competitions

```powershell
python download_competitions.py
```

The script downloads:

- `e-pgd-pml-fall-2026_a` — Track A hand detection
- `hand-gesture-recognition-competition-track-b` — Track B gesture classification

KaggleHub stores the files in its cache. Track A is normally located at:

```text
C:\Users\hp\.cache\kagglehub\competitions\e-pgd-pml-fall-2026_a\track_a_data
```

## 5. Run Track A

The portable notebook and chunked inference workflow are described below.
The detector's final-training mode can also be started explicitly:

```powershell
python track_a_detector.py --train-final
```

Training and inference can be computationally expensive.
The default `rich` feature mode combines HOG, uniform LBP, HSV/YCrCb histograms, edge-orientation histograms, and gradient statistics. Use `--feature-mode hog` to reproduce the HOG-only baseline. The selected feature mode is saved with the model.

## 6. Run internal validation

```powershell
python track_a_detector.py `
  --validation `
  --output validation_predictions.csv `
  --max-train-images 10000 `
  --max-validation-images 1000
```

Validation reports mean IoU using people held out from training. Track A's Kaggle metric is mean box IoU.

Analyze validation failures:

```powershell
python analyze_validation_errors.py validation_predictions.csv
```

The report categorizes missed/false-positive detections, poor localization, and acceptable detections, and summarizes IoU by ground-truth hand area.

## Compare classical CV changes

To compare colour spaces, thresholding, morphology, contours, and HOG on the same validation images:

```powershell
python run_classical_experiments.py --limit 50
```

The report is saved as `classical_experiment_results.csv`. Compare `mean_iou` first, then `iou_ge_0_50` and `iou_ge_0_75`. Only keep a change if its score improves on the same fixed validation set.

## Frozen-SVM quality-ranking experiment

The separate experiment compares SVM confidence, predicted localization quality,
and a fixed combination of the two on the same sliding-window candidates. It
does not retrain or overwrite the SVM. Training candidates come only from the
non-held-out people; hard negatives have no pixel overlap with any annotated
hand. The ranker uses the existing rich crop descriptor and image-relative box
geometry.

```powershell
python quality_ranking_experiment.py `
  --model track_a_hog_linearsvc_v2_rich_d121cd465f7c_validation.joblib `
  --validation-csv quality_ranker_validation.csv `
  --output-dir quality_ranking_experiment_results
```

The validation CSV must contain exactly 500 distinct IDs from the configured
person split. The output directory must not already exist. The script writes
per-image predictions as it runs, plus a final summary and the first 30
side-by-side overlays (green is the annotated hand, red is the selected box).
Candidate recall is the fraction of images with at least one candidate at the
stated IoU threshold; it bounds what any ranker of these candidates can do.
The low-IoU and no-hand-overlap rates are **not** face false-positive rates:
the dataset does not label faces or background regions.

The provided SVM artifact does not record its training person IDs. Its
validation-split provenance therefore cannot be independently established from
the artifact. For a verifiable person-disjoint comparison, supply
`--svm-train-users` with a CSV containing a `user_id` column documenting the
SVM's training people. The script checks this manifest against all held-out
people. It saves the new ranker only when this manifest is supplied, all 500
images were evaluated, and a new ranking beats SVM ranking by mean IoU.
Selecting a winner on those same 500 images is optimistic; confirm it on
additional held-out people before deployment.

## Person-disjoint classical baseline and proposal study

The following commands create new output directories and leave older models
unchanged. The validation ID file must contain the same 500 person-held-out
images. Training records, training-person IDs, all held-out-person IDs, seed,
configuration, and dataset hashes are saved with the new model.

```powershell
python track_a_person_baseline.py --output-dir person_disjoint_svm_baseline
python evaluate_person_baseline.py --model-dir person_disjoint_svm_baseline `
  --output-dir person_disjoint_svm_validation
python track_a_proposal_benchmark.py --output-dir classical_proposal_benchmark_recheck
python track_a_proposal_benchmark.py --output-dir classical_selective_search_recheck `
  --methods selective_search_fast
python train_track_a_hard_negative.py --baseline-dir person_disjoint_svm_baseline `
  --output-dir classical_hard_negative_classifier
python train_track_a_box_regressor.py --baseline-dir person_disjoint_svm_baseline `
  --output-dir classical_box_regressor
python evaluate_classical_candidates.py --baseline-dir person_disjoint_svm_baseline `
  --classifier-dir classical_hard_negative_classifier `
  --regressor-dir classical_box_regressor --output-dir classical_classifier_validation_recheck
```

The hard-negative classifier uses only the baseline training images and excludes
windows overlapping any annotated hand. It combines HOG, LBP, colour, edge,
and contour-shape features; it is an unvalidated experiment until evaluated on
the held-out images. Face annotations are unavailable, so mined background
cannot be reliably subdivided into faces and other regions. Selective search
requires the contrib OpenCV package listed in `requirements_track_a.txt`; avoid
installing both `opencv-python` and `opencv-contrib-python` in one environment.
The comparison tests the classifier on the top 100 SVM windows and reports
recall for that reduced pool. Coarse-to-fine refinement uses the top SVM window
as its seed. Regression is fitted only on annotated training proposals; its
reported candidate recall describes the **pre-regression** pool.

## Candidate IoU regression and pairwise ranking

Train candidate-level regressors and a within-image pairwise ranker from the
documented non-held-out training people:

```powershell
$env:PYTHONPATH = "C:\path\to\opencv-contrib-python"
python track_a_iou_ranker.py train `
  --baseline-dir person_disjoint_svm_baseline `
  --output track_a_iou_rankers.joblib `
  --train-images 100
python track_a_iou_ranker.py evaluate `
  --baseline-dir person_disjoint_svm_baseline `
  --rankers track_a_iou_rankers.joblib `
  --output-dir track_a_iou_ranker_validation
```

Training samples are selected per image from high-IoU, medium-IoU,
high-confidence hand-free negatives, and additional candidates. The saved
`*_dataset.npz` retains per-candidate feature vectors, IoUs, boxes, source
flags, image IDs, and person IDs. Validation prediction uses image features and
proposal sources only; annotation boxes are used after ranking solely to score
the evaluation. The evaluator compares SVM order, five IoU regressors,
pairwise ranking, their SVM-score combinations, and box voting/weighted box
fusion. It reports top-1 IoU, per-method top-5 oracle IoU, full-pool candidate
recall, ranking regret, person-macro IoU, and end-to-end per-image inference
time. Resume a checkpointed 500-image evaluation with `--resume`.

This is still an experimental ranker; use the fixed validation summary to
decide whether it improves the detector. Face-specific false-positive
frequencies cannot be computed without face annotations.

For the fixed seed-42 split, the original stride-80 candidate generator's mean
best IoU was 0.6106, recall at 0.50 was 83.0%, and recall at 0.75 was 11.8%.
The stride-40 generator reached 0.7144, 96.6%, and 41.2%, respectively. These
are **oracle candidate** statistics, not detection performance. Choosing a
proposal method using the 500-image set also makes it a development set; an
additional person-disjoint test set is needed for an unbiased final claim.

## Runtime profile

Profile the fixed person-independent baseline on a held-out subset:

```powershell
python track_a_profile.py `
  --model-dir person_disjoint_svm_baseline `
  --limit 20 `
  --output track_a_runtime_profile.json
```

The output reports load, candidate generation/feature/classifier time,
candidate count, peak RSS, traced Python memory, median latency, and p95
latency.

## Portable notebook and chunked inference

### Assignment baseline (stride 16, hard negatives)

`track_a_spec_baseline.ipynb` trains and validates the baseline as specified: grayscale
HOG, `LinearSVC(C=0.01)`, about 10 random negatives per image, one round of
hard-negative mining, and a 64x64 window with stride 16 over a 1/1.25 pyramid. Run
its cells in order; every stage resumes from saved files. Output is in
`track_a_chunks_sklearn172_auto/spec_baseline/`. It does not change the frozen SVM.

### 2,000-image ranker (LambdaRank vs regression)

`track_a_ranker_v2.py` compares four rankers on selective-search boxes: regression
and LambdaRank (`rank:ndcg`), each with 16 or 48 training boxes per quality grade.

Run the notebook with `MODE = 'ranker_v2'` to train and validate. Set
`RANKER_WORKERS = 1` if memory runs out. Training is resumable: each mined
image is cached with **all** its boxes, so changing sampling or model settings does
not require mining again. The winner is chosen on held-out *training* people, before
the 400 validation images are scored, and the report gives a person-level 95%
interval for its gain over the previous model. Output is in
`track_a_chunks_sklearn172_auto/ranker_v2/`.

#### Kaggle submission with the winning ranker

`track_a_kaggle_submission.ipynb` predicts the test set with
`regressor_48_per_grade`, an XGBoost second stage and box correction (the
selection from `track_a_reranker_improve.ipynb`). Attach
`track_a_improved_model.joblib` (the exported vocabulary and models) and
the competition data, turn Internet on, and use Save & Run All. It writes
`/kaggle/working/submission.csv`.

### Second-stage re-ranker

`track_a_reranker.ipynb` re-scores the 50 best `regressor_48_per_grade` boxes
using HOG, colour, skin, edge and surrounding-area features, and can blend the
top boxes. It needs the completed `ranker_v2` cache and model, refits the first
stage in person-separated folds, chooses blend settings on training people and
compares against the first stage on the 400 development images. Outputs are in
`track_a_chunks_sklearn172_auto/reranker/`.

`track_a_reranker_improve.ipynb` then tests colour HOG, mirrored examples,
stronger learners and box correction on top of the saved re-ranker features,
choosing on training people. Outputs are in
`track_a_chunks_sklearn172_auto/reranker_improve/`.

`track_a_reranker_5000.ipynb` refits that winner on all 5,000 reference training
images, compares it with the 2,000-image model and, if it is reliably better,
exports `kaggle_5000/track_a_improved_model.joblib`.

`track_a_refinement.ipynb` tests an additional box-correction model trained on
person-separated, out-of-fold predictions from the 5,000-image training set.
It compares against the saved 5,000-image results without changing that model.
The same 400 images remain a development set, not an independent final test.

`track_a_rescore.ipynb` tests re-scoring the 5,000-image model's corrected
top-50 candidates and a second learned correction. It tunes on training people,
then compares against the saved 5,000-image model and reports candidate recall
on the same 400 development images. It does not modify the original SVM.

`track_a_cascade.ipynb` builds on the re-score run (run it first). It adds
shifted and resized copies of the best boxes, trains a ranker and box correction
on them, and tests a 100-box shortlist. Settings are chosen on training people
the first stage never saw, then compared with the re-score model on the same
400 development images.

### Local selective-search ranker

The notebook defaults to `MODE = 'selective_ranker'` and
`TRAIN_IMAGE_COUNT = 500` for a pilot. In VS Code, select the existing
`track-a` kernel, restart it, and choose **Run All** from this repository.
This mode uses `track_a_selective_ranker.py` and the existing companion
Python files and saved 400-image XGBoost validation artifacts.

For training people only, the experiment generates selective-search boxes,
samples high-IoU, medium-IoU, and non-overlapping background candidates,
and fits a SIFT visual vocabulary plus a separate quality regressor.
Background samples are not explicitly labelled faces or SVM-mined hard
negatives. At validation time the ranker scores selective-search boxes
without using annotations to choose one. The report compares selected-box
IoU with the saved earlier quality model on the same 400 held-out images.
The earlier model used 5,000 training images, so the 500-image pilot also
differs in training size. Face-specific false positives cannot be measured
without face annotations.

Training candidates and SIFT descriptors are checkpointed per image under
`track_a_chunks_sklearn172_auto\selective_training_cache`; increasing
`TRAIN_IMAGE_COUNT` reuses compatible cached images but refits the vocabulary
and ranker. Identical runs also reuse the saved model and per-image validation
checkpoints. If interrupted, restart the kernel and run again with the same
settings and environment. The earlier oracle run did not save proposal boxes,
so validation must generate them again.

## Track B gesture classification

`track_b_classifier.py` implements the Track B requirements using only
handcrafted features and classical ML:

- HOG, uniform local binary pattern, HSV histogram, Canny edge, and grayscale
  histogram features.
- RBF-SVM, LinearSVM, Extra Trees, and Random Forest models.
- Soft-voting ensemble prediction.
- Person-independent validation through `user_id`/`person_id`/`subject_id`.

Run person-independent validation:

```powershell
python track_b_classifier.py `
  --data-dir C:\path\to\track_b_data `
  --validation `
  --train-fraction 0.8
```

Create the Kaggle submission:

```powershell
python track_b_classifier.py `
  --data-dir C:\path\to\track_b_data `
  --output track_b_submission.csv
```

The script does not use CNNs, YOLO, MediaPipe, pretrained vision models,
transfer learning, or external vision APIs.

The output directory printed as `Selective ranker output:` contains
`summary.json`, `predictions.csv`, the experimental model, and overlays for
the first 20 images. Selective search previously averaged about nine seconds
per image **before** SIFT and ranking: both training and validation may take
hours. A higher oracle score does not guarantee a better detector. The new
model is not automatically deployed or used by `quality_submission`; confirm
any improvement on additional unseen people before considering deployment.

### Local proposal-oracle comparison

Set `MODE = 'proposal_oracle'`. In VS Code, select the
existing `track-a` kernel, restart it, and choose **Run All**. Run from this
repository: this mode imports `track_a_proposal_oracle.py` and its companion
Python files. It also requires the saved 400-image XGBoost validation run and
the earlier experiment artifacts. It does not train or modify a model.

The comparison tests edge contours, colour contours, and fast selective search
(using images resized to at most 640 pixels on their longest side) against the
saved sliding-window proposals on the identical 400 development images.
Per-image checkpoints are saved under
`track_a_chunks_sklearn172_auto\proposal_oracle\<signature>\validation_cache`.
If interrupted, restart the kernel and run the notebook again with the same
code, data, and environment to resume. `PROPOSAL_BATCH_SIZE = 400` processes
all remaining images; a smaller value pauses after that many new images, and
rerunning continues the remainder. The final `summary.json` reports the number
of completed images: only 400/400 is the complete comparison.

The reported best IoU is an **oracle** that uses annotations to select a
candidate; it is not the accuracy of a usable detector. Selective search can
take several seconds per image and produces many proposals.

### XGBoost local ranking experiment

Set `MODE = 'xgb_experiment'` to compare a newly
trained `XGBRanker` against the saved 5,000-image histogram-gradient model and
the frozen SVM on the same 400 held-out images. It does not retrain the SVM or
replace the current Kaggle model. Install the pinned ranking dependency in the
existing `track-a` environment without changing the packages used to create
the saved candidate cache:

```powershell
& "$env:USERPROFILE\miniforge3\envs\track-a\python.exe" -m pip install --no-deps "xgboost==2.1.4"
```

In VS Code, select the `track-a` kernel, restart it, and run all notebook cells.
The notebook requires the completed reference experiment directory
`track_a_chunks_sklearn172_auto\experiments\6218909f89b227fe9bc3ca2be5a30406b429ff6735566ad2d6b71f549abe3c4c`
including `settings.json`, `experimental_models.joblib`, and `training_cache`.
If the directory or a candidate file is missing, the model and settings are
required but missing candidates are mined again. Source, model, input,
candidate settings and package versions must match; incompatibilities stop
the run instead of silently reusing data.

Set `TRAIN_IMAGE_COUNT = 5000` and `EXPERIMENT_TOP_K = 100` to match the
previous model's training size and candidate count. Candidate features are cached per image in
`track_a_chunks_sklearn172_auto\shared_candidate_cache`, independent of the
requested training-image count. Compatible candidates from the reference run
are imported on demand, so changing only the number of images reuses existing
features and mines new images as needed. Changed images, extraction code,
versions or proposal settings cannot reuse those features; this comparison
requires the reference experiment's extraction settings and stops if they
differ. Changing the training count still requires **retraining the ranker**;
a model trained on a different set of images is not equivalent. An identical
completed run reuses its trained model and per-image validation checkpoints.
The 5,000-image baseline stays fixed when changing XGBoost's training count.

The new output directory is printed as `XGBoost experiment output:` and holds
the model, manifests, per-image checkpoints, `predictions.csv`, and
`summary.json`. Check the 400-image mean IoU and latency against the baseline;
improvement is not guaranteed. This is a development-set comparison and does
not automatically create or change a Kaggle submission.

### Local 400-image model comparison

To run the earlier comparison, select `MODE = 'experiment'`. From this folder, install
dependencies and the VS Code notebook kernel if they are missing:

```powershell
cd C:\Users\hp\Downloads\Hand_Gesture_Detection_Project
python -m pip install -r requirements_track_a.txt ipykernel
python -m unittest test_track_a_notebook
```

Open `track_a_kaggle_inference.ipynb` in VS Code, select that Python
environment as the kernel, and choose **Run All**. The first cell checks for
scikit-learn 1.7.2 and installs it only if necessary. Internet is required for
installation. Restart the kernel if an incompatible version was already
imported.

The earlier experiment mines candidates from the configured training images and
compares classifiers, IoU rankers, combined SVM/quality scores, and box
regressors against the existing detector on the same 400 held-out images.
The experiment ranks the top 100 SVM proposals per image
(`EXPERIMENT_TOP_K = 100`), matching the stronger of the prior local
comparisons. The original submission pipeline remains at its top-100 setting
(`TOP_K = 100`). The new experiment is stored under a separate settings
signature and does not overwrite previous results.
Validation excludes every person represented in the earlier 500-image set.
It checks model/data provenance and fails if there are not enough eligible
images. The frozen SVM and existing classifier and regressor are never
overwritten. Additional training data is an experiment, not a guarantee of
higher IoU or faster inference.

The notebook expects Track A's `train.csv` and `photos\train` under
`C:\Users\hp\.cache\kagglehub\competitions\e-pgd-pml-fall-2026_a\track_a_data`,
the three existing model artifacts, `person_disjoint_svm_baseline\heldout_users.csv`,
and `quality_ranker_validation.csv`. Set the corresponding paths in the
configuration cell if stored elsewhere. Only load trusted joblib files.

Mining and evaluation can take many hours and training may require substantial
memory. Progress and the output folder are printed. Per-image mining and
validation caches resume on rerun only for the same inputs, settings, code and
package versions; the model-fitting phase restarts if interrupted before it
finishes. Keep the experiment directory to resume. Outputs include manifests,
`predictions.csv`, `summary.json`, experimental models and 10 side-by-side
overlays. Green boxes are annotated hands and red boxes are selections. Face
annotations are unavailable, so no-hand-overlap is not a face-specific rate.
Candidate recall is measured before box regression. Timing excludes image I/O
and training and includes shared feature extraction for each applicable method.
The summary also reports the mean best-candidate IoU for the full and top-k
proposal pools and the mean difference between the top-k oracle and selected
IoU. For regression methods this difference can be negative, since regression
can move a box beyond the original pool; it is not their ranking regret.

If Windows locks the completed temporary model during its final rename, the
notebook retries the save. On rerun with unchanged settings and dependencies,
it checks the interrupted artifact and inputs before promoting the temporary
model and resuming validation. If the file remains locked, close other programs
accessing it and rerun; do not delete the temporary artifact. An incomplete
or incompatible temporary model stops recovery with an error.

These 400 images are a **development set** if used to choose a model, not an
unbiased final test. No result or improvement is assumed, and no experimental
model is automatically substituted into the original submission pipeline. An
optional quality-ranker submission mode is documented below.

For Kaggle experiment mode, attach the competition training data, the three
trusted model files, `heldout_users.csv`, and `quality_ranker_validation.csv`.
Explicitly configure paths if multiple files have the same name. To resume in
a new Kaggle session, preserve the experiment output as a private dataset and
copy its signature-named folder back into `OUTPUT_DIR/experiments` before
running; attaching it alone does not restore it. Kaggle working storage may not
persist. The notebook is self-contained.

### Submit with the experimental quality ranker

To try the best model from the local 400-image comparison, upload these two
files from the printed experiment output directory as a Kaggle Dataset, keeping
them together in the same folder:

- `experimental_models.joblib`
- `settings.json`

Do not upload the `training_cache` or `validation_cache`. In the notebook's
configuration cell set `MODE = 'quality_submission'`, attach the competition
dataset, the **same frozen SVM model** used in the experiment, and the dataset
containing those two experiment files, then choose **Run All**. This mode does
not require the older classifier/regressor or the interrupted-run checkpoint
dataset. If Kaggle finds multiple model files with the same name, set
`MODEL_PATH`, `QUALITY_MODEL_PATH`, and `QUALITY_SETTINGS_PATH` explicitly.

The notebook checks the saved experiment settings, feature-code signature,
candidate settings, and SVM file hash before inference. It checkpoints each
test image separately, so a rerun can resume with the same inputs. The output
to submit is
`/kaggle/working/track_a_chunks_sklearn172_auto/quality_hist_gradient_combined/submission.csv`.
This is an experimental submission; the local validation gain does not
guarantee a higher Kaggle score. The original `MODE = 'submission'` remains
available as a separate fallback.
Use the matching notebook version for an older ranker: experiment source-code
signatures are checked, so this updated notebook may reject models created by
an earlier version. Keep the existing Kaggle notebook and model artifacts for
the current best submission.

### Submission and recovery

Set `MODE = 'submission'` before choosing **Run All**. In submission mode the
notebook uses the existing models and does not train them. On Kaggle, attach the
competition data, a Kaggle Dataset containing the three
compatible model files (`svm.joblib`, `classifier.joblib`, and
`regressor.joblib`), and a private dataset containing saved chunk files from
the interrupted notebook run. You do not need to upload project Python files.
The notebook finds uniquely named model and sample-submission files under
`/kaggle/input`; when paths are ambiguous, set `MODEL_PATH`, `CLASSIFIER_PATH`,
`REGRESSOR_PATH`, `TEST_DIR`, and `SAMPLE_SUBMISSION` explicitly in the
configuration cell. For local use, set these paths explicitly. Do not upload
credentials or private data. Only load trusted joblib models.

Download the interrupted run's chunk CSVs and matching `.csv.meta.json`
files for chunks 0 through 6, plus `chunk_0007.csv.checkpoint.json`. Attach
them together as a private Kaggle dataset; a folder name or execution log
alone is insufficient. In a fresh Kaggle session, select **Run All**. The
notebook automatically locates and restores these files, refuses conflicting
copies, then resumes and validates every chunk before writing `submission.csv`.
It checks for scikit-learn 1.7.2 and installs that version
before importing it if necessary. Installation requires Kaggle internet
access unless the version is already present. If an incompatible version has
already been imported, start a fresh session before running the notebook.
The installed version is printed; incompatible model-version warnings are
treated as errors. The new default output folder is
`/kaggle/working/track_a_chunks_sklearn172_auto`, separate from earlier runs.
Keep the same models, image filenames, notebook code, dependency versions,
chunk size and settings when resuming.

After repeated kernel deaths, the recovery notebook defaults to one worker
and checkpoints each completed image. It disables OpenCV's optimized backend:
this avoided a reproducible Canny crash on the reported crop. Features matched
exactly on 12 sampled crops, but equivalence for all images and completion
within a given runtime are not guaranteed. Earlier results and new results may
use different backends; legacy chunk metadata did not record the backend.
The notebook preserves the existing run signature to allow this explicitly
chosen mixed-backend recovery, records backend provenance in new checkpoints
and chunk metadata, and writes `submission.csv.meta.json` alongside the final
CSV. `not_recorded` means the backend used for earlier predictions is unknown
from their saved metadata. It prints each image name before processing; if the
kernel dies again, preserve the newest checkpoint and note the last printed
name. One worker or the unoptimized backend may be slower. Worker count,
checkpoint interval and OpenCV backend do not change the legacy run signature.
Every 100 completed images, the notebook prints current-chunk seconds per image
and an estimated remaining duration. This extrapolates the current rate and is
not a guarantee; image sizes and processing times vary.

The recovery defaults require seven complete chunks and the chunk 7
checkpoint, matching the reported run. If that checkpoint is unavailable
but chunks 0 through 6 were saved, explicitly set
`REQUIRE_CHUNK_7_CHECKPOINT = False` to recompute chunk 7. If no output files
survived, they cannot be recovered from logs; set
`REQUIRED_COMPLETED_CHUNKS = 0` and `REQUIRE_CHUNK_7_CHECKPOINT = False` only
to deliberately start over. Source, model, dependency or input mismatches
cause an error rather than accepting incompatible predictions.

The notebook uses the documented person-disjoint HOG SVM, the hard-negative
classifier, and the box regressor with the evaluated top 100 candidates.
Their previous comparison measured 0.1179 mean IoU on 500 held-out images,
versus 0.0825 for the SVM alone. Those are not Kaggle scores; the user-reported
Kaggle score was 0.12157. The 400-image comparison and its runtime have not been
measured. The aspirational 0.70 target
is not established. The classifier and regressor add work per image and may
make inference slower than SVM alone. Use the same held-out people to compare
any setting changes, and attach all three matching model artifacts. The
notebook checks their baseline hash and training-person provenance.

Alternatively, the separate command-line utility can run the same detector.
Its chunks are not compatible with the notebook. A PowerShell command for one
chunk is:

```powershell
$data = "$env:USERPROFILE\.cache\kagglehub\competitions\e-pgd-pml-fall-2026_a\track_a_data"
python track_a_chunk_inference.py infer `
  --model person_disjoint_svm_baseline\svm.joblib `
  --classifier classical_hard_negative_classifier\classifier.joblib `
  --regressor classical_box_regressor\regressor.joblib `
  --test-dir "$data\test" `
  --output track_a_chunks\chunk_0000.csv `
  --chunk-index 0 `
  --chunk-size 1000 `
  --checkpoint-every 100 `
  --workers 2 `
  --resume
```

Repeat with chunk indices 1 through 8 and filenames `chunk_0001.csv` through
`chunk_0008.csv`, then merge:

```powershell
python track_a_chunk_inference.py merge `
  --chunks track_a_chunks\chunk_0000.csv track_a_chunks\chunk_0001.csv track_a_chunks\chunk_0002.csv track_a_chunks\chunk_0003.csv track_a_chunks\chunk_0004.csv track_a_chunks\chunk_0005.csv track_a_chunks\chunk_0006.csv track_a_chunks\chunk_0007.csv track_a_chunks\chunk_0008.csv `
  --test-dir "$data\test" `
  --sample-submission "$data\sample_submission.csv" `
  --output track_a_chunks\submission.csv
```

The notebook and the separate command-line utility use different checkpoint
formats; do not mix their chunks. The notebook checkpoints every image by
default; the command-line utility defaults to every 100 images. Both use
atomic JSON checkpoints and a metadata sidecar. Restore the checkpoint for an
interrupted chunk, and both `.csv` and
`.csv.meta.json` for each completed chunk. Download them or save them as a
Kaggle dataset before the session ends; `/kaggle/working` is not durable across
session resets. Restore the files to `OUTPUT_DIR` in the next session. Source
and all three model byte hashes and test filenames must match; image contents
are not hashed. Checkpoints or chunks from the earlier SVM-only notebook are
incompatible with this pipeline and cannot be mixed. Older `.partial.csv`
checkpoints cannot be resumed by this utility.
For an explicit reset, move that chunk's CSV, metadata, and checkpoint aside
after preserving them; rerun the chunk from the beginning.

The merge rejects duplicate, missing, extra, invalid or changed chunk data.
Unreadable images stop processing rather than creating a partial submission.
The classifier features are reused for the selected box's regression. The
notebook uses bounded worker threads and limits native-library threads; the
separate command-line utility uses worker processes. Models are loaded once
per notebook session. HOG and rich feature extraction remain expensive.
Parallel workers may increase memory use or be slower, so compare
`WORKERS = 1` and `2` on your own hardware.
Chunking allows recovery; it does not guarantee completion before a Kaggle
timeout.

Run the focused tests manually when ready:

```powershell
python -m unittest test_track_a_chunk_inference test_track_a_notebook
```

To repeat the prior person-disjoint 500-image comparison manually, use a
new output directory (this is computationally expensive):

```powershell
python evaluate_classical_candidates.py `
  --baseline-dir person_disjoint_svm_baseline `
  --classifier-dir classical_hard_negative_classifier `
  --regressor-dir classical_box_regressor `
  --output-dir classical_classifier_validation_recheck
```

The original measured summary is preserved in
`archive\experiment_outputs\classical_classifier_validation\summary.json`.
The comparison evaluates several methods; the notebook uses the
`hard_negative_regressed` method. Check prediction equivalence and benchmark
the notebook path separately before submitting.

## Track B: validation and Kaggle notebook

Open `track_b_kaggle.ipynb` in Jupyter or upload it to Kaggle. It is
self-contained apart from the Track B competition data and uses only
handcrafted pixels/HOG and SVMs trained from scratch. It uses Track B's
`train.csv`, `photos\train`, and supplied `crop_recipe.py`, and splits by
`user_id`. Install local dependencies with
`python -m pip install -r requirements_track_b.txt` and use a Python Jupyter
kernel.

Run the validation cells first. The notebook compares the 10,000-image pixel
baseline with HOG/SVM models using different C values, a wider RBF kernel,
and up to 50,000 training images. It retains the earlier 20,000- and
30,000-image candidates and tests C=20 with 40,000 and 50,000 images. It reports macro-F1, per-class results,
confusion matrix and timing, and saves validation CSVs in `track_b_output`.
These experiments can take substantially longer than the previous notebook;
set `TRACK_B_MAX_TRAIN` lower if needed. Model selection on the same validation
set is optimistic, so confirm on additional held-out people. An improved
validation score does not guarantee a better Kaggle score.

For Kaggle, attach the Track B competition data; the notebook searches
`/kaggle/input` automatically. If multiple matches exist, set
`DATA_DIR_OVERRIDE` in the configuration cell to the correct folder. Track A
predictions and data are not required. Enable
`RUN_SUBMISSION` and run the submission cell. It trains the selected
model and writes `submission.csv` and `track_b_model.joblib` in the output
directory, replacing files with those names. Submit the CSV manually; the
notebook does not upload it. The actual competition files still need an
end-to-end check once the download finishes.

To run focused tests:

```powershell
python -m unittest test_track_b_workflow
```
