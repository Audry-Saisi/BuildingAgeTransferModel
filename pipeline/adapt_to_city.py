"""Stage 2: adapt the Stage-1 (Madrid) model to a target city with n labelled pixels per class.

Evaluate (cross-validation on the transfer set, one or more sample sizes):
    python adapt_to_city.py --target amsterdam_data.parquet --city Amsterdam \
        --stage1 models/stage1_madrid.pkl --n 5,25,50,100,200 --evaluate --folds 5 --repeats 2 --seed 42

Predict unlabelled pixels (e.g. a held-out test file) after adapting with n labelled pixels per class:
    python adapt_to_city.py --target amsterdam_data.parquet --city Amsterdam \
        --stage1 models/stage1_madrid.pkl --n 25 --seed 42 --predict test.parquet --out preds_n25.csv

Evaluation protocol: the labelled target pixels are split into stratified folds. For each held-out fold,
n pixels per class are drawn (seeded) from the other folds as the labelled support set, Stage 2 is fitted
on them, and macro-F1 is computed on the held-out fold. Unlabelled spectra of all target pixels are used
for feature standardisation and neighbour smoothing (no labels).
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix

from building_age.data import load_parquet, load_bin
from building_age.pipeline import city_table, load_stage1, TargetCity, sample_support
from building_age.transfer import C4

ap = argparse.ArgumentParser()
ap.add_argument('--target', required=True, help='labelled target-city parquet (or directory of binary columns)')
ap.add_argument('--city', default='Amsterdam')
ap.add_argument('--stage1', default='models/stage1_madrid.pkl')
ap.add_argument('--n', default='25', help='labelled pixels per class; comma-separated list allowed')
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--evaluate', action='store_true')
ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--repeats', type=int, default=2)
ap.add_argument('--predict', default=None, help='parquet of pixels to label (labels not needed)')
ap.add_argument('--out', default='predictions.csv')
ap.add_argument('--report', default='results_transfer.json')
a = ap.parse_args()
NS = [int(x) for x in a.n.split(',')]

t0 = time.time()
stage1 = load_stage1(a.stage1)
load = lambda p: load_bin(p) if Path(p).is_dir() else load_parquet(p)
raw = load(a.target)
n_target_rows = len(raw['year'])
if a.predict:
    # stack test pixels with the transfer pixels so both share neighbourhood context
    rp = load(a.predict)
    rp['weighted_mean_year'] = np.full(len(rp['year']), np.nan, np.float32)
    raw = {k: np.concatenate([raw[k], rp[k]]) for k in raw if k in rp}
T = city_table(raw, a.city)
tc = TargetCity(T, stage1)
y = T['y']
labelled = np.where(y > 0)[0]
print(f'{a.city}: {len(y):,} pixels ({len(labelled):,} labelled)  setup {time.time() - t0:.0f}s', flush=True)
print(f'zero-shot macro-F1 on labelled pixels: {f1_score(y[labelled], tc.zero_shot()[labelled], average="macro"):.4f}')

if a.evaluate:
    report = {}
    for n in NS:
        scores, cms = [], []
        for r in range(a.repeats):
            skf = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed + r)
            for k, (tr, te) in enumerate(skf.split(labelled, y[labelled])):
                rng = np.random.default_rng([a.seed, n, r, k])
                s = sample_support(y, labelled[tr], n, rng)
                L = tc.adapt(s, n, seed=a.seed)
                q = labelled[te]
                p = C4[L[q].argmax(1)]
                scores.append(f1_score(y[q], p, average='macro'))
                cm = confusion_matrix(y[q], p, labels=C4).astype(float); cms.append(cm / cm.sum(1, keepdims=True))
        report[n] = dict(f1_mean=float(np.mean(scores)), f1_std=float(np.std(scores)), f1_all=scores,
                         confusion=np.mean(cms, 0).tolist())
        print(f'n={n:4d}/class  macro-F1 {np.mean(scores):.4f} ± {np.std(scores):.4f}  '
              f'({len(scores)} fits, {time.time() - t0:.0f}s)', flush=True)
    json.dump(report, open(a.report, 'w'), indent=1)

if a.predict:
    pred_rows = np.isnan(T['wmy'])
    n = NS[0]
    s = sample_support(y, labelled, n, np.random.default_rng(a.seed))
    L = tc.adapt(s, n, seed=a.seed)
    P = np.exp(L[pred_rows])
    out = pd.DataFrame({'px_key': T['px'][pred_rows], 'py_key': T['py'][pred_rows],
                        'pred_class': C4[L[pred_rows].argmax(1)],
                        **{f'p{c}': P[:, c - 1] for c in C4}})
    out.to_csv(a.out, index=False)
    print(f'wrote {len(out):,} predictions to {a.out}')
