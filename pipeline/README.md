# Script pipeline (alternative to the notebooks)

Run these commands from inside `pipeline/`. The data files live in `../data/` (see the main README).

> The notebooks in `../notebooks/` hold the final, presented model. This folder is the earlier command-line version, with its own models and results, kept for reproducibility and comparison.

## Contents

| Path | What it is |
|---|---|
| `models/stage1_madrid.pkl` | Stage-1 model trained on all Madrid pixels (age-class classifier + construction-year regressor) |
| `train_stage1.py` | Builds features and trains / cross-validates Stage 1 |
| `adapt_to_city.py` | Stage 2: adapts Stage 1 to a target city with `--n` labelled pixels per class (evaluate or predict) |
| `building_age/` | Library: data loading, features, transfer method |

Requirements: Python ≥ 3.10, numpy, pandas, pyarrow, scipy, scikit-learn ≥ 1.4.

## Reproduce

```bash
# Stage 1 (≈ 5 min; --cv adds ≈ 30 min)
python train_stage1.py --source ../data/madrid_train.parquet --city Madrid --out models/stage1_madrid.pkl --cv

# Stage 2 cross-validation on the Amsterdam transfer set, all five sample sizes
python adapt_to_city.py --target ../data/amsterdam_data.parquet --city Amsterdam \
    --stage1 models/stage1_madrid.pkl --n 5,25,50,100,200 --evaluate --folds 5 --repeats 2 --seed 42

# Stage 2 for one sample size, predicting a held-out file
python adapt_to_city.py --target ../data/amsterdam_data.parquet --city Amsterdam \
    --stage1 models/stage1_madrid.pkl --n 25 --seed 42 --predict ../data/amsterdam_test.parquet --out preds_n25.csv
```

All randomness is seeded (`--seed`, default 42).

## Results

| Evaluation | Macro-F1 (mean ± sd) | Notebook baseline |
|---|---|---|
| Madrid, random 5-fold CV | 0.711 ± 0.004 | 0.618 ± 0.004 |
| Madrid, spatial-block 5-fold CV (~1 km blocks) | 0.638 ± 0.022 | — |
| Amsterdam, zero-shot (no labels) | 0.570 | 0.343 |
| Amsterdam, n = 5/class (5-fold × 2) | 0.602 ± 0.022 | 0.544 |
| Amsterdam, n = 25/class (5-fold × 2) | 0.655 ± 0.022 | 0.599 |
| Amsterdam, n = 50/class (5-fold × 2) | 0.690 ± 0.013 | 0.608 |
| Amsterdam, n = 100/class (5-fold × 2) | 0.720 ± 0.007 | 0.613 |
| Amsterdam, n = 200/class (5-fold × 2) | 0.740 ± 0.005 | 0.615 |

The plot of F1 against log2(sample size) is in `figures/f1_vs_log2n.png`. Per-fold scores and confusion matrices are in `results_transfer.json` and `models/stage1_madrid.cv.json`.

## XGBoost pipeline (`xgboost_pipeline.py`)

```bash
pip install xgboost   # tested with 2.1.4
python xgboost_pipeline.py stage1 --source ../data/madrid_train.parquet --cv          # ~7 min, +50 min with --cv
python xgboost_pipeline.py transfer --target ../data/amsterdam_data.parquet --n 5,25,50,100,200
```

| Evaluation | XGBoost, residual boosting | HistGradientBoosting pipeline |
|---|---|---|
| Madrid, random 5-fold CV | 0.706 ± 0.007 | 0.711 ± 0.004 |
| Madrid, spatial-block 5-fold CV | 0.638 ± 0.018 | 0.638 ± 0.022 |
| Amsterdam, zero-shot (smoothed) | 0.629 | 0.570 (unsmoothed) |
| Amsterdam, n = 5/class | **0.637 ± 0.006** | 0.602 ± 0.022 |
| Amsterdam, n = 25/class | **0.670 ± 0.018** | 0.655 ± 0.022 |
| Amsterdam, n = 50/class | **0.699 ± 0.012** | 0.690 ± 0.013 |
| Amsterdam, n = 100/class | **0.727 ± 0.007** | 0.720 ± 0.007 |
| Amsterdam, n = 200/class | **0.743 ± 0.007** | 0.740 ± 0.005 |

*Residual boosting* fits shallow, regularised XGBoost trees on the Amsterdam labels with the Madrid model's raw
scores passed as `base_margin`, so the new trees learn only a correction to Madrid. Also evaluated: `continue`
(append trees to the Madrid booster) and `blend` (residual LR + target XGBoost); both are slightly behind.
Models: `models/xgb_stage1_clf.json`, `models/xgb_stage1_year.json`; CV report `models/xgb_stage1_cv.json`;
transfer report `models/xgb_transfer_Amsterdam.json`.

## Method in brief

1. **Features (356 per pixel).** The annual series (1984–2025) is cleaned and gap-filled as in Notebook 3, then
   summarised: per-band and index means, standard deviations and medians; four decade means; late-minus-early
   difference; linear slope; year-on-year change statistics; and a **change-point fit** per channel (year,
   size and strength of the best single step). Pixels built after 1984 show a construction step; older ones do not.
   Each feature is also averaged over the pixel's 8 neighbours (spectra only, never labels).
2. **Stage 1 (Madrid).** Gradient-boosted trees (class-balanced) give class probabilities, and a second booster
   predicts construction year.
3. **Stage 2 (target city, n labels per class).**
   * *Residual logistic regression:* logits = log p_Madrid + Z·W + b, with an L2 penalty on W. A large penalty keeps
     the Madrid model and only re-biases the classes; a smaller one lets the target labels reshape it.
   * *Target booster* on [Madrid log-probs, predicted year, features], used from 25 labels/class upwards.
   * The two are blended in log space, with the weight and penalty set by n (`building_age/transfer.py`).
   * *Spatial smoothing:* each pixel's log-probabilities are blended with the mean of its neighbours' (radius 2).
     Buildings in a block were usually built together.

## Assumptions to be aware of

* Neighbourhood features and smoothing assume the pixels to be predicted are available together with their
  spatial neighbours' spectra (as in the transfer set). In predict mode, the test pixels are stacked with the
  transfer pixels so that both share neighbourhood context.
* The penalty and blend schedule were chosen on the Amsterdam transfer set, using different random draws from
  the reported evaluation.
