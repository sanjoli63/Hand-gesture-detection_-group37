# Hand Gesture Detection Project (Group 37)

Classical computer vision and machine learning only: no deep learning, no
pretrained models and no external vision APIs.

| | Track A: hand detection | Track B: gesture classification |
|---|---|---|
| Task | Predict the box around the hand | Name the gesture (15 classes) |
| Metric | Mean IoU (box overlap, 0 to 1) | Macro-F1 (0 to 1) |
| Final method | Stacked localisation cascade | HOG features + RBF SVM |
| Best Kaggle score | **0.66045** | **0.97001** |

## Submission zips

The project is submitted as one zip per track. This README is in both.

| | `Group37_TrackA.zip` | `Group37_TrackB.zip` |
|---|---|---|
| Trained models | `kaggle_5000/track_a_improved_model.joblib`, `track_a_rescore_final.joblib`, `track_a_cascade_final.joblib` | `track_b_model.joblib` |
| Predict on your computer | `predict.py --track a` | `predict.py --track b` |
| Predict on Kaggle | `track_a_kaggle_submission.ipynb` | `track_b_kaggle_predict.ipynb` |
| Training code | `track_a*.py` and `track_a*.ipynb` | `track_b_workflow.py`, `track_b_kaggle.ipynb` |
| Requirements | `requirements.txt` | `requirements.txt` (same as `requirements_track_b.txt`) |
| Presentation | Included | Included |

Neither zip contains the competition data. Each track's sections below apply to
its own zip; links to the other track's files only work in the full project.

To create a submission on Kaggle:

1. Upload the zip as a dataset (**Datasets → New Dataset**). Do not upload it on
   the competition's submission screen, which only takes a CSV.
2. Create a notebook and import the Kaggle notebook listed above, taken from the
   unzipped folder.
3. Add your dataset and that track's competition data as inputs.
4. Turn Internet on and choose **Save Version → Save & Run All**.
5. Download `submission.csv` from the version's **Output** tab.

## Setup

Python 3.11 was used. The two tracks' models were saved with different
scikit-learn versions, so use a separate environment for each. From the
unzipped folder:

```powershell
# Track A zip, or Track B zip
python -m pip install -r requirements.txt
```

In the full project folder, use `requirements_track_b.txt` for Track B.

Add `ipykernel` to run the notebooks.

## Get predictions from the trained models

```powershell
# Track A: a folder of photos. Output columns: id,x,y,w,h (normalised).
python predict.py --track a --images <photo folder> --output track_a_submission.csv

# Track B: a folder of 64x64 hand crops. Output columns: id,label.
python predict.py --track b --images <crop folder> --output track_b_submission.csv
```

Add `--sample sample_submission.csv` to keep the competition's row order. Track A
takes several seconds per image; a stopped run resumes from its `.partial.csv`.
Delete that file if the models or images have changed.

| Model file | Used for |
|---|---|
| `kaggle_5000/track_a_improved_model.joblib` | Track A first ranking |
| `track_a_rescore_final.joblib` | Track A box correction |
| `track_a_cascade_final.joblib` | Track A cascade |
| `track_b_model.joblib` | Track B classifier |

`predict.py` uses the same Track A files as the Kaggle submission (0.66045). The
local 0.667 validation used the 5,000-image re-ranker's box correction in place
of `track_a_rescore_final.joblib`, so the two setups differ slightly.

Install `opencv-contrib-python` only, not `opencv-python` as well. Track A needs
the contrib package for selective search.

To download the data, create a Kaggle API token at
<https://www.kaggle.com/settings/api>, save it as
`%USERPROFILE%\.kaggle\access_token`, accept both competition rules, then run:

```powershell
python authenticate.py
python download_competitions.py
```

Never commit the token.

---

# Track A: hand detection

## Goal

Given a photo of a person, return one box around the hand. **IoU** is the overlap
between the predicted and true box divided by their combined area. 1 is a
perfect box and 0 is a complete miss.

## Where we started, and why we changed

The first approach was a **HOG + linear SVM sliding-window detector**: slide a
window over the image at several scales and let the SVM decide whether each
window is a hand. It often picked faces and background, and reached only about
0.09 mean IoU locally.

The final method therefore **does not use that SVM**. It generates better
candidate boxes with selective search, then learns how good each box is.

## Final pipeline

1. **Propose boxes** with selective search.
2. **First ranking:** score every box and keep the best 100 distinct ones.
3. **Correct** each box (move and resize it towards the hand).
4. **Cascade ranking:** score the corrected boxes again with richer features.
5. **Add copies** of the best boxes, slightly shifted and resized, and score them.
6. **Second correction:** correct the top 20 and score them again.
7. **Fuse:** average the winning box with strongly overlapping, high-scoring
   boxes.

## Techniques used

| Technique | What it does | Why we used it |
|---|---|---|
| Selective search | Groups similar image regions into candidate boxes | Finds far tighter boxes than fixed-size windows |
| SIFT visual words | Describes local keypoints and counts them over 32 K-means "words", for the whole box and its four quarters | Cheap description for the first ranking |
| HOG | Histograms of edge directions | Captures the shape of the hand and fingers |
| Colour and skin histograms | HSV and YCrCb colour, skin-pixel layout | Separates skin from background |
| Edge statistics and context | Edge strength in the box, and how it differs from its surroundings | Helps tell a tight box from a loose one |
| Box geometry | Size, shape and position relative to the image | Rules out unlikely boxes |
| IoU regression | Predicts a box's IoU instead of only "hand / not hand" | Ranks boxes by how well they fit |
| XGBoost and histogram gradient boosting | Boosted decision trees for ranking and correction | Handle mixed features well |
| Bounding-box regression | Predicts how to shift and resize a box | Tightens loose boxes |
| Mirrored examples | Also trains on left-right flipped images | More training variety |
| Jittered boxes | Shifted and resized copies of good boxes | Reaches positions selective search missed |
| Box fusion | Score-weighted average of overlapping winners | Reduces the effect of a single poor choice |
| Person-disjoint validation | No person appears in both training and validation | Gives an honest estimate for new people |

## Results

Local scores on the same 400 validation images of people not used in training:

| Step | Mean IoU | IoU ≥ 0.50 | IoU ≥ 0.75 |
|---|---:|---:|---:|
| HOG + linear SVM (sliding window) | 0.087 | 7.0% | 0.8% |
| Linear SVM with hard-negative mining (stride 16) | 0.098 | 8.0% | 2.0% |
| Quality ranker on the SVM's windows | 0.203 | 18.0% | 1.5% |
| Selective search + quality regression | 0.270 | – | – |
| + second-stage re-ranker (top 50) | 0.458 | 52.8% | 21.3% |
| + mirroring, XGBoost, box correction (2,000 images) | 0.529 | 62.0% | 32.5% |
| Same method, 5,000 images | 0.540 | 62.5% | 35.5% |
| + re-scoring corrected boxes | 0.566 | 68.3% | 41.0% |
| **+ stacked cascade (final)** | **0.667** | **81.5%** | **52.8%** |

The cascade's gain over the previous step was 0.101 (95% interval 0.079 to
0.123).

Kaggle leaderboard:

| Submission | Score |
|---|---:|
| Early sliding-window detector | 0.06264 |
| SVM + hard negatives + box regression | 0.12157 |
| Later classical iteration | 0.15780 |
| Submission labelled "trained on 5000 images" (settings not recorded) | 0.19884 |
| Second-stage re-ranker | 0.46575 |
| Improved model, 2,000 images | 0.53285 |
| **Stacked cascade** | **0.66045** |

## What did not help much

- Hard-negative mining for the SVM: a very small gain.
- Colour HOG in place of grayscale HOG.
- LambdaRank (pairwise ranking) was worse than IoU regression.
- Training the same method on 5,000 instead of 2,000 images: only +0.011.

## Limitations

- The 400 validation images were reused to choose between methods, so the local
  score is slightly optimistic. The Kaggle score is the better independent check.
- If the best candidate were always chosen, mean IoU would be about 0.816.
  Ranking is still the main thing to improve.
- The data has no face labels, so face false positives cannot be counted.
- The pipeline takes several seconds per image, so it is not real-time.

## How to run

**Predict on Kaggle (no training):** open
[track_a_kaggle_submission.ipynb](track_a_kaggle_submission.ipynb). Attach the
competition data and a dataset with these three files:

| File name in the dataset | Source in this repository |
|---|---|
| `track_a_improved_model.joblib` | `kaggle_5000/track_a_improved_model.joblib` (use this one, not the copy in the root folder) |
| `track_a_rescore_final.joblib` | `track_a_rescore_final.joblib` |
| `track_a_cascade_final.joblib` | `track_a_cascade_final.joblib` |

Turn Internet on, choose **Save & Run All** and submit
`/kaggle/working/submission.csv`. Only load model files you trust.

**Training order:**

1. `track_a_kaggle_inference.ipynb` with `MODE = 'ranker_v2'`
2. `track_a_reranker.ipynb`
3. `track_a_reranker_improve.ipynb`
4. `track_a_reranker_5000.ipynb`
5. `track_a_rescore.ipynb`
6. `track_a_cascade.ipynb`

Each step reuses caches from earlier ones in
`track_a_chunks_sklearn172_auto/`, which is several GB and not in Git.
Rebuilding everything from a fresh copy also needs the earlier experiment
outputs and takes many hours.

---

# Track B: gesture classification

## Goal

Given a 64x64 test crop, name one of 15 gestures: call, dislike, fist, four,
grabbing, grip, one, palm, peace, point, rock, stop, three_gun, thumb_index,
two_up. Training crops are made from the supplied photos and hand boxes.

## Notebook approach

1. Prepare training and validation crops with the competition's recipe:
   10% margin, square padding, and Lanczos resize to 64x64. Test images are
   already cropped.
2. Convert crops to grayscale and extract either 28x28 pixel values or HOG.
3. Standardise features and train an RBF-kernel SVM from scratch.
4. Compare models on people held out from training; retrain the selected
   candidate on labelled people before producing test predictions.

## Techniques used

| Technique | What it does | Why we used it |
|---|---|---|
| Standard crop recipe | Makes training crops in the same way as the test crops | Using a different crop method gave misleading results |
| Raw pixels (baseline) | 28×28 grayscale values | A simple reference point |
| HOG | Edge directions in small cells | Finger positions define a gesture |
| Feature standardisation | Puts all features on the same scale | SVMs are sensitive to scale |
| RBF SVM | Non-linear decision boundaries | Classifies gestures using the extracted features |
| Tuning `C` and `gamma` | Compares settings on validation data | Balances fitting and generalising |
| More training data | Compare up to 65,000 crops | Earlier comparisons improved the score |
| Person-disjoint split | Splits by `user_id` | Avoids scoring on people seen in training |

## Results

| Kaggle version | Notebook techniques compared | Kaggle macro-F1 |
|---|---|---:|
| Version 2 | Grayscale pixels and HOG with RBF SVMs; up to 10,000 crops | 0.95133 |
| Version 3 | Added SVM tuning and a 20,000-crop HOG candidate | 0.95698 |
| Version 4 | Added 30,000-crop HOG candidates; selected HOG, C=20, gamma=`scale` | 0.96095 |
| Version 5 | Added 40,000- and 50,000-crop HOG candidates | 0.96996 |
| **Version 6** | Added 60,000- and 65,000-crop HOG candidates; selected HOG, 65,000 crops, C=20, gamma=`scale` | **0.97001** |

These are scores for the submitted notebooks, not for every candidate they
compared. The selected candidates for Versions 2, 3 and 5 were not recorded.
The bundled `track_b_model.joblib` is the Version 6 model: an RBF SVM on HOG
features, trained on 65,000 crops with C=20 and `gamma='scale'` (about 320 MB,
too large for GitHub, so it is shipped in the Track B zip only).

An earlier local check using the competition crop recipe scored 0.849
macro-F1 with 450 training and 150 person-disjoint validation crops after
model selection. This is a separate, small validation result, not a Kaggle
score.

### Version 4 person-disjoint validation

The following comparisons used the same 3,000 held-out images. Values are
macro-F1, not Kaggle scores. The validation set was used for model selection,
so its selected score is optimistic.

| Features | Training crops | RBF SVC C | Gamma | Validation macro-F1 |
|---|---:|---:|---|---:|
| 28x28 grayscale pixels | 10,000 | 1 | scale | 0.701947 |
| HOG | 2,000 | 5 | scale | 0.906788 |
| HOG | 10,000 | 1 | scale | 0.934645 |
| HOG | 10,000 | 5 | scale | 0.946228 |
| HOG | 10,000 | 20 | scale | 0.946926 |
| HOG | 10,000 | 5 | 0.5 / feature count | 0.940010 |
| HOG | 20,000 | 5 | scale | 0.957116 |
| HOG | 30,000 | 5 | scale | 0.959429 |
| HOG | 30,000 | 20 | scale | **0.959801** |

The selected Version 4 model had 0.961 accuracy. Its weakest per-class F1
scores were `one` (0.90), `two_up` (0.92), `peace` (0.93), and `rock` (0.94).
The earlier local 0.883 result used a different crop method and is not
comparable to results using the competition recipe.

### Version 6 person-disjoint validation

The same 3,000 held-out images, HOG features, C=20 and gamma=`scale`:

| Training crops | Validation macro-F1 | Accuracy | Prediction time per image |
|---:|---:|---:|---:|
| 40,000 | 0.964651 | 0.965667 | 33 ms |
| 50,000 | 0.969097 | 0.970000 | 38 ms |
| 60,000 | 0.970604 | 0.971333 | 42 ms |
| 65,000 (selected) | **0.970834** | **0.971667** | 44 ms |

Times are on the Kaggle CPU; reading, cropping and HOG add about 11 ms. The
weakest per-class F1 scores of the selected model were `one` (0.92), `two_up`
(0.94), `peace` (0.95) and `rock` (0.96). The most frequent mistake was
`two_up` read as `one` (12 images). The full confusion matrix is in the
presentation.

## How to run

**Predict on Kaggle with the saved model (no training):** upload the Track B zip
as a Kaggle dataset and run
[track_b_kaggle_predict.ipynb](track_b_kaggle_predict.ipynb). It writes
`/kaggle/working/submission.csv`.

**Main notebook:** [track_b_kaggle.ipynb](track_b_kaggle.ipynb) runs on Kaggle or in
Jupyter. If `track_b_model.joblib` is attached or in the working folder, it loads
it and writes `track_b_output/submission.csv` without training. Otherwise it
validates, trains and saves a model first. Set `RETRAIN = True` to train even
when a model exists, or `RUN_SUBMISSION = False` for validation only. Set
`DATA_DIR_OVERRIDE` if the data is not found automatically.

---

# Files

| File | Purpose |
|---|---|
| `track_a_cascade.py` / `.ipynb` | Final Track A training and validation |
| `track_a_rescore.py` / `.ipynb` | Re-scoring corrected boxes |
| `track_a_reranker*.py` / `.ipynb` | Second-stage ranking and improvements |
| `track_a_ranker_v2.py` | First-stage quality ranker |
| `track_a_detector.py` | Original HOG + SVM detector |
| `track_a_kaggle_submission.ipynb` | Final Track A Kaggle prediction |
| `track_b_workflow.py`, `track_b_kaggle.ipynb` | Final Track B workflow |
| `test_*.py` | Unit tests |
| `archive/` | Earlier experiments and models (full project only, not in the zips) |

Quick tests (the Track B test also needs `nbformat`, installed with `jupyter`):

```powershell
# Track A zip
python -m unittest test_track_a_cascade

# Track B zip
python -m unittest test_track_b_workflow
```
