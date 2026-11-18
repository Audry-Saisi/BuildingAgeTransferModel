# Building Age from Space: Madrid → Amsterdam Transfer

**DSRH 2026 Hackathon: Building Age Classification**

We predict how old the buildings in each 30 m × 30 m pixel are from 42 years (1984–2025) of Landsat satellite images. A model trained in **Madrid** is adapted to **Amsterdam** using only a handful of Amsterdam labels (5 to 200 per class).

![Predicted building age in Amsterdam](figures/hero_amsterdam.png)

## The task

Each pixel is classified into one of four building-age classes:

| Class | Madrid | Amsterdam |
|---|---|---|
| 1 | before 1960 | before 1945 |
| 2 | 1960–1984 | 1945–1984 |
| 3 | 1984–2004 | 1984–2004 |
| 4 | 2004–2024 | 2004–2024 |

The model is trained on Madrid and transferred to Amsterdam with n = 5, 25, 50, 100 and 200 labelled pixels per class. Performance is macro-F1, reported as mean ± sd over 5 folds × 2 repeats.

## Results

| Evaluation | Tutorial baseline | **Our model** |
|---|---|---|
| Madrid (5-fold CV) | 0.618 | **0.695 ± 0.005** |
| Amsterdam, no labels (zero-shot) | 0.343 | **0.632** |
| Amsterdam, n = 5 per class | 0.544 ± 0.032 | **0.639 ± 0.008** |
| Amsterdam, n = 25 per class | 0.599 ± 0.018 | **0.673 ± 0.019** |
| Amsterdam, n = 50 per class | 0.608 | **0.700 ± 0.013** |
| Amsterdam, n = 100 per class | 0.613 | **0.725 ± 0.008** |
| Amsterdam, n = 200 per class | 0.615 ± 0.004 | **0.742 ± 0.004** |

<img src="figures/f1_vs_log2n.png" width="600" alt="Macro-F1 against log2 of labels per class">

Compared with a model trained only on Amsterdam labels, transfer from Madrid adds about **+0.15 macro-F1 at 5 labels per class**. The advantage shrinks as more labels become available.

## Method

1. **Cleaning.** For each pixel and year, keep the first cloud-free observation. Remove haze (Blue > 15,000, which includes a hazy Landsat 7 scene from 29 May 2003). Interpolate missing years. The result is one cube per city: pixels × 42 years × 6 bands.
2. **Pre-analysis (EDA).** The data showed four things that shaped the plan:
   - New buildings leave a *construction step* in the time series.
   - The classes are imbalanced.
   - Amsterdam looks darker than Madrid, especially in infrared (a domain gap).
   - Building age is spatially clustered.
3. **Features (356 per pixel).** Five spectral indices (NDVI, NDBI, UI, MNDWI, BSI), statistics, decade means, trends and year-on-year change, plus a **change-point fit** per band: the year, size and strength of the biggest step. The same 178 features are also averaged over the 8 neighbouring pixels (spectra only, never labels).
4. **Madrid model.** Class-balanced XGBoost.
5. **Transfer: residual boosting.** The Madrid model's scores become a fixed starting point (`base_margin`). A few shallow, regularised trees learn only Amsterdam's *correction*, and their depth and number grow with n.
6. **Spatial smoothing.** Each pixel's prediction is blended with its neighbours' within about 60 m.

**Quantum experiment.** An 8-qubit quantum-kernel SVM (IQP/ZZ feature map, Havlíček et al. 2019, simulated exactly) scored 0.631 at 25 labels per class. That matches a classical SVM (0.643) but stays below XGBoost. The key fix was choosing the kernel bandwidth without labels, to avoid exponential concentration.

## Repository layout

```
├── notebooks/
│   ├── 04_xgboost_transfer.ipynb     # main pipeline: cleaning → features → Madrid model → transfer → figures
│   └── 05_quantum_kernel_svm.ipynb   # quantum-kernel SVM experiment (run after 04)
├── models/                           # trained Madrid XGBoost model (+ year regressor, transfer report)
├── results/                          # quantum results, numbers used in the presentation
├── figures/                          # EDA, results and quantum figures
├── presentation/                     # slide decks (PPTX + PDF) and written justification
├── pipeline/                         # earlier command-line version of the pipeline (see its README)
└── data/                             # put the parquet files here (not included)
```

Notebooks 01–03 are the organisers' tutorial notebooks and are not included.

## How to run

```bash
git clone https://github.com/<your-username>/building-age-transfer.git
cd building-age-transfer
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Put `madrid_train.parquet` and `amsterdam_data.parquet` in `data/` (see [data/README.md](data/README.md)).
2. Open `notebooks/04_xgboost_transfer.ipynb` and run all cells. Feature building takes about 1 minute, the Madrid model about 7 minutes, and transfer a few minutes. It writes models to `models/` and a feature cache to `cache/`.
3. Optionally run `notebooks/05_quantum_kernel_svm.ipynb`. It reuses the cache and model from step 2.

All randomness uses a fixed seed (`SEED = 42`).

To use the trained model without retraining:

```python
import xgboost as xgb
madrid = xgb.XGBClassifier()
madrid.load_model('models/xgb_stage1_clf.json')
```

## Limitations

- Random cross-validation is somewhat optimistic because neighbouring pixels are similar. Holding out whole ~1 km blocks of Madrid lowers the score by about 0.07.
- The two pre-1984 classes are hardest to separate, because they leave no construction step in the 1984–2025 record.
- Neighbour features and smoothing need the neighbours' spectra at prediction time.

## Team

DSRH 2026 Hackathon: [Audry]

## Licence

Code: MIT (see [LICENSE](LICENSE)). The Landsat-derived datasets belong to the hackathon organisers and are not redistributed here.
