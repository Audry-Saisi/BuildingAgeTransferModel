"""Train the Stage-1 (Madrid) model and, optionally, cross-validate it.

    python train_stage1.py --source madrid_train.parquet --city Madrid --out models/stage1_madrid.pkl --cv

--cv reports macro-F1 (mean ± std over folds) and the row-normalised confusion matrix, for both
random stratified 5-fold CV (challenge protocol) and spatial-block 5-fold CV (~1 km blocks).
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import f1_score, confusion_matrix

from building_age.data import load_parquet, load_bin
from building_age.pipeline import city_table, train_stage1, save_stage1
from building_age.transfer import neighbour_graph, smooth, C4

ap = argparse.ArgumentParser()
ap.add_argument('--source', required=True, help='source-city parquet (or directory of .f4/.i4 columns)')
ap.add_argument('--city', default='Madrid')
ap.add_argument('--out', default='models/stage1_madrid.pkl')
ap.add_argument('--cv', action='store_true')
ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()

t = time.time()
raw = load_bin(a.source) if Path(a.source).is_dir() else load_parquet(a.source)
T = city_table(raw, a.city)
print(f'{a.city}: {len(T["y"]):,} pixels, {T["X"].shape[1]} features  ({time.time() - t:.0f}s)', flush=True)

if a.cv:
    keep = T['y'] > 0
    X, y = T['X'][keep], T['y'][keep]
    G = neighbour_graph(T['px'][keep], T['py'][keep], radius=2)
    blocks = (T['px'][keep] // 33) * 100000 + (T['py'][keep] // 33)
    report = {}
    for scheme in ['random', 'spatial']:
        split = (StratifiedKFold(a.folds, shuffle=True, random_state=a.seed).split(X, y) if scheme == 'random'
                 else GroupKFold(a.folds, shuffle=True, random_state=a.seed).split(X, y, blocks))
        oof = np.zeros((len(y), 4)); fold = np.zeros(len(y), int)
        for k, (tr, va) in enumerate(split):
            m = train_stage1(dict(X=X[tr], y=y[tr], wmy=T['wmy'][keep][tr], names=T['names'], city=a.city), with_regressor=False)
            oof[va] = m['clf'].predict_proba(X[va]); fold[va] = k
        L = smooth(np.log(np.clip(oof, 1e-4, 1)), G, 2.0, 1)
        p = C4[L.argmax(1)]
        f = [f1_score(y[fold == k], p[fold == k], average='macro') for k in range(a.folds)]
        cm = confusion_matrix(y, p, labels=C4).astype(float); cm /= cm.sum(1, keepdims=True)
        report[scheme] = dict(f1_mean=float(np.mean(f)), f1_std=float(np.std(f)), f1_folds=f, confusion=cm.tolist())
        print(f'{scheme:8s} CV macro-F1 {np.mean(f):.4f} ± {np.std(f):.4f}', flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(Path(a.out).with_suffix('.cv.json'), 'w'), indent=1)

model = train_stage1(T)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
save_stage1(model, a.out)
print(f'saved {a.out}  ({time.time() - t:.0f}s total)')
