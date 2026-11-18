"""
XGBoost pipeline: Madrid Stage-1 model  ->  few-shot transfer to Amsterdam.

    # 1) Stage 1: train on Madrid, cross-validate (random + spatial-block folds), save the model
    python xgboost_pipeline.py stage1 --source data/madrid_train.parquet --cv

    # 2) Stage 2: adapt to Amsterdam with n labelled pixels per class, cross-validated
    python xgboost_pipeline.py transfer --target data/amsterdam_data.parquet --n 5,25,50,100,200

Design notes
------------
* Class imbalance: balanced sample weights (w_c = N / (K * N_c)), not oversampling.
* Number of trees: early stopping on a *spatially blocked* validation split. Neighbouring 30 m pixels are
  near-duplicates, so a random validation split stops too late.
* Leakage: every feature uses spectra only. Labels are used only for fitting, never as inputs.
* Stage 2 strategies (all evaluated with the same folds, seeds and support draws):
    residual  - new trees fitted on the target labels with the Madrid margins as base_margin, so the
                trees learn a correction to Madrid rather than a model from scratch. Shallow, heavily
                regularised trees; the number of rounds grows with n.
    continue  - keep boosting the Madrid booster on the target labels (classic fine-tuning), small eta.
    blend     - residual logistic regression (Madrid log-probs as offset) blended with a target-city
                XGBoost, then spatial smoothing. Same recipe as building_age/transfer.py, with XGBoost
                as the target-city booster.
  The neighbour smoothing of log-probabilities (radius 2, label-free) is applied to every strategy.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from building_age.data import load_bin, load_parquet
from building_age.pipeline import city_table, sample_support
from building_age.transfer import C4, fit_offset_lr, log_softmax, neighbour_graph, smooth

# ════════════════════════════════════════════════════════════════════════════
# Configuration
# ════════════════════════════════════════════════════════════════════════════
SEED = 42
NTHREAD = -1  # all cores

STAGE1_PARAMS = dict(
    objective='multi:softprob', num_class=4, eval_metric='mlogloss',
    tree_method='hist', max_bin=256,
    eta=0.05,                 # small learning rate + early stopping
    max_depth=6,
    min_child_weight=5,       # >= 5 weighted pixels per leaf: limits memorising single pixels
    subsample=0.8,            # row subsampling
    colsample_bytree=0.5,     # 356 correlated features: sample half per tree
    colsample_bynode=0.8,
    reg_lambda=2.0, reg_alpha=0.0, gamma=0.0,
    seed=SEED, nthread=NTHREAD,
)
STAGE1_MAX_ROUNDS = 3000
EARLY_STOP = 100

YEAR_PARAMS = dict(objective='reg:squarederror', eval_metric='rmse', tree_method='hist', eta=0.05,
                   max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.5,
                   reg_lambda=2.0, seed=SEED, nthread=NTHREAD)

# Stage 2: (max_depth, rounds) by labels per class. Fewer, shallower trees when labels are scarce.
RESIDUAL_SCHEDULE = {5: (2, 10), 25: (2, 40), 50: (3, 60), 100: (3, 100), 200: (4, 150)}
CONTINUE_SCHEDULE = {5: 5, 25: 20, 50: 40, 100: 60, 200: 100}   # extra rounds on the Madrid booster
# residual-LR penalty and LR weight in the blend (from the HGB experiments)
BLEND_SCHEDULE = {5: (3.0, 1.0), 25: (3.0, 0.7), 50: (0.3, 0.7), 100: (0.1, 0.5), 200: (0.1, 0.3)}


def nearest(schedule, n):
    return schedule[min(schedule, key=lambda k: abs(np.log(k) - np.log(n)))]


# ════════════════════════════════════════════════════════════════════════════
# Data
# ════════════════════════════════════════════════════════════════════════════
def load_city(path, city, cache_dir='cache'):
    """Features for one city, cached as .npz because feature building takes ~30 s per city."""
    cache = Path(cache_dir) / f'features_{city}.npz'
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files} | {'city': city, 'names': list(z['names'])}
    raw = load_bin(path) if Path(path).is_dir() else load_parquet(path)
    T = city_table(raw, city)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=T['X'], y=T['y'], wmy=T['wmy'], px=T['px'], py=T['py'], names=np.array(T['names']))
    return T


def balanced_weights(y):
    counts = np.bincount(y, minlength=5)[1:]
    w = len(y) / (4 * counts)
    return w[y - 1]


def spatial_blocks(px, py, size=33):
    """~1 km blocks (33 Landsat pixels) used as CV groups."""
    return (px // size) * 100_000 + (py // size)


def macro_f1(y, p):
    return f1_score(y, p, average='macro')


# ════════════════════════════════════════════════════════════════════════════
# Stage 1 (Madrid)
# ════════════════════════════════════════════════════════════════════════════
def fit_stage1(X, y, groups, names, seed=SEED, verbose=False):
    """Early-stop on a spatially blocked 15 % holdout, then refit on everything with the found rounds."""
    tr, va = next(GroupKFold(n_splits=7, shuffle=True, random_state=seed).split(X, y, groups))
    params = STAGE1_PARAMS | {'seed': seed}
    dtr = xgb.DMatrix(X[tr], label=y[tr] - 1, weight=balanced_weights(y[tr]), feature_names=names)
    dva = xgb.DMatrix(X[va], label=y[va] - 1, weight=balanced_weights(y[va]), feature_names=names)
    probe = xgb.train(params, dtr, STAGE1_MAX_ROUNDS, evals=[(dva, 'val')],
                      early_stopping_rounds=EARLY_STOP, verbose_eval=200 if verbose else False)
    rounds = int((probe.best_iteration + 1) * 1.1)   # slightly more trees for ~15 % more data
    dall = xgb.DMatrix(X, label=y - 1, weight=balanced_weights(y), feature_names=names)
    return xgb.train(params, dall, rounds), rounds


def predict_proba(booster, X, names):
    return booster.predict(xgb.DMatrix(X, feature_names=names))


def stage1_cv(T, folds=5, seed=SEED):
    """Random stratified CV (challenge protocol) and spatial-block CV (realistic for unseen districts)."""
    X, y, names = T['X'], T['y'], T['names']
    groups = spatial_blocks(T['px'], T['py'])
    G = neighbour_graph(T['px'], T['py'], radius=2)
    report = {}
    for scheme in ['random', 'spatial']:
        splitter = (StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y) if scheme == 'random'
                    else GroupKFold(folds, shuffle=True, random_state=seed).split(X, y, groups))
        oof, fold_id, rounds = np.zeros((len(y), 4)), np.zeros(len(y), int), []
        for k, (tr, va) in enumerate(splitter):
            t = time.time()
            booster, r = fit_stage1(X[tr], y[tr], groups[tr], names, seed=seed + k)
            oof[va] = predict_proba(booster, X[va], names)
            fold_id[va] = k; rounds.append(r)
            print(f'  [{scheme}] fold {k}: {r} trees, F1 {macro_f1(y[va], C4[oof[va].argmax(1)]):.4f} '
                  f'({time.time() - t:.0f}s)', flush=True)
        for tag, L in [('raw', np.log(np.clip(oof, 1e-6, 1))),
                       ('smoothed', smooth(np.log(np.clip(oof, 1e-6, 1)), G, 2.0, 1))]:
            p = C4[L.argmax(1)]
            f = [macro_f1(y[fold_id == k], p[fold_id == k]) for k in range(folds)]
            cm = confusion_matrix(y, p, labels=C4).astype(float)
            cm /= cm.sum(1, keepdims=True)
            report[f'{scheme}_{tag}'] = dict(f1_mean=float(np.mean(f)), f1_std=float(np.std(f)), f1_folds=f,
                                             confusion=cm.round(4).tolist(), trees=rounds)
            print(f'{scheme:8s} {tag:9s} macro-F1 {np.mean(f):.4f} ± {np.std(f):.4f}', flush=True)
    return report


def top_features(booster, k=20):
    gain = booster.get_score(importance_type='gain')
    return sorted(gain.items(), key=lambda kv: -kv[1])[:k]


def run_stage1(a):
    T = load_city(a.source, 'Madrid')
    print(f'Madrid: {T["X"].shape[0]:,} pixels x {T["X"].shape[1]} features', flush=True)
    out = Path(a.models); out.mkdir(parents=True, exist_ok=True)
    if a.cv:
        rep = stage1_cv(T, folds=a.folds, seed=a.seed)
        json.dump(rep, open(out / 'xgb_stage1_cv.json', 'w'), indent=1)
    groups = spatial_blocks(T['px'], T['py'])
    t = time.time()
    clf, rounds = fit_stage1(T['X'], T['y'], groups, T['names'], seed=a.seed, verbose=True)
    reg = xgb.train(YEAR_PARAMS, xgb.DMatrix(T['X'], label=T['wmy'], feature_names=T['names']), rounds)
    clf.save_model(out / 'xgb_stage1_clf.json')   # JSON: portable across XGBoost versions
    reg.save_model(out / 'xgb_stage1_year.json')
    print(f'final Stage-1: {rounds} trees ({time.time() - t:.0f}s); saved to {out}/')
    print('top features by gain:')
    for name, g in top_features(clf, 15):
        print(f'   {name:32s} {g:8.1f}')


# ════════════════════════════════════════════════════════════════════════════
# Stage 2 (target city)
# ════════════════════════════════════════════════════════════════════════════
class Target:
    """Label-free quantities for the target city, computed once."""

    def __init__(self, T, clf, reg):
        self.T, self.names = T, T['names']
        d = xgb.DMatrix(T['X'], feature_names=self.names)
        self.margin = clf.predict(d, output_margin=True)          # Madrid raw scores (n, 4)
        self.LP = log_softmax(self.margin)                          # Madrid log-probabilities
        self.yhat = reg.predict(d)                                  # Madrid-predicted construction year
        self.Z = StandardScaler().fit_transform(np.hstack([T['X'], self.yhat[:, None]]))
        self.F = np.hstack([self.LP, self.yhat[:, None], T['X']])
        self.F_names = [f'madrid_logp_c{c}' for c in C4] + ['madrid_year'] + self.names
        self.graph = neighbour_graph(T['px'], T['py'], radius=2)
        self.clf = clf


def residual_boost(tg, s, y_s, n, seed):
    """Trees fitted on target labels, starting from the Madrid margins (base_margin)."""
    depth, rounds = nearest(RESIDUAL_SCHEDULE, n)
    params = dict(objective='multi:softprob', num_class=4, tree_method='hist', eta=0.1, max_depth=depth,
                  min_child_weight=1, subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0,
                  seed=seed, nthread=NTHREAD)
    F = np.hstack([tg.yhat[:, None], tg.T['X']])
    names = ['madrid_year'] + tg.names
    dtr = xgb.DMatrix(F[s], label=y_s - 1, base_margin=tg.margin[s], feature_names=names)
    b = xgb.train(params, dtr, rounds)
    dall = xgb.DMatrix(F, base_margin=tg.margin, feature_names=names)
    return log_softmax(b.predict(dall, output_margin=True))


def continue_boost(tg, s, y_s, n, seed):
    """Fine-tune: append trees to the Madrid booster using only target labels."""
    rounds = nearest(CONTINUE_SCHEDULE, n)
    params = STAGE1_PARAMS | dict(eta=0.05, max_depth=3, min_child_weight=1, reg_lambda=5.0, seed=seed)
    dtr = xgb.DMatrix(tg.T['X'][s], label=y_s - 1, feature_names=tg.names)
    b = xgb.train(params, dtr, rounds, xgb_model=tg.clf.copy())
    return log_softmax(b.predict(xgb.DMatrix(tg.T['X'], feature_names=tg.names), output_margin=True))


def target_xgb(tg, s, y_s, n, seed):
    """Target-city XGBoost on [Madrid log-probs, predicted year, features] (used inside the blend)."""
    params = dict(objective='multi:softprob', num_class=4, tree_method='hist', eta=0.05,
                  max_depth=4 if n >= 100 else 3, min_child_weight=max(1, len(s) // 100),
                  subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0, seed=seed, nthread=NTHREAD)
    b = xgb.train(params, xgb.DMatrix(tg.F[s], label=y_s - 1, feature_names=tg.F_names), 150)
    return np.log(np.clip(b.predict(xgb.DMatrix(tg.F, feature_names=tg.F_names)), 1e-6, 1))


def blend(tg, s, y_s, n, seed):
    lam, w = nearest(BLEND_SCHEDULE, n)
    L = fit_offset_lr(tg.Z[s], tg.LP[s], y_s, lam)(tg.Z, tg.LP)
    if w < 1:
        L = log_softmax(w * L + (1 - w) * target_xgb(tg, s, y_s, n, seed))
    return L


STRATEGIES = {'residual': residual_boost, 'continue': continue_boost, 'blend': blend}


def run_transfer(a):
    models = Path(a.models)
    clf = xgb.Booster(); clf.load_model(models / 'xgb_stage1_clf.json')
    reg = xgb.Booster(); reg.load_model(models / 'xgb_stage1_year.json')
    T = load_city(a.target, a.city)
    tg = Target(T, clf, reg)
    y = T['y']; lab = np.where(y > 0)[0]
    print(f'{a.city}: {len(y):,} pixels; zero-shot macro-F1 {macro_f1(y[lab], C4[tg.LP[lab].argmax(1)]):.4f}  '
          f'(smoothed {macro_f1(y[lab], C4[smooth(tg.LP, tg.graph)[lab].argmax(1)]):.4f})', flush=True)

    strategies = a.strategies.split(',')
    NS = [int(v) for v in a.n.split(',')]
    report = {s: {} for s in strategies}
    for n in NS:
        scores = {s: [] for s in strategies}
        t = time.time()
        for r in range(a.repeats):
            skf = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed + r)
            for k, (tr, te) in enumerate(skf.split(lab, y[lab])):
                rng = np.random.default_rng([a.seed, n, r, k])     # same support for every strategy
                s = sample_support(y, lab[tr], n, rng)
                q = lab[te]
                for name in strategies:
                    L = smooth(STRATEGIES[name](tg, s, y[s], n, a.seed), tg.graph, 2.0, 1)
                    scores[name].append(macro_f1(y[q], C4[L[q].argmax(1)]))
        for name in strategies:
            report[name][n] = dict(f1_mean=float(np.mean(scores[name])), f1_std=float(np.std(scores[name])),
                                   f1_all=scores[name])
        print(f'n={n:4d}/class  ' + '  '.join(f'{name}: {np.mean(v):.4f} ± {np.std(v):.4f}'
                                               for name, v in scores.items()) + f'  ({time.time() - t:.0f}s)',
              flush=True)
    json.dump(report, open(models / f'xgb_transfer_{a.city}.json', 'w'), indent=1)


# ════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('stage1')
    p1.add_argument('--source', required=True)
    p1.add_argument('--cv', action='store_true')
    p1.add_argument('--folds', type=int, default=5)
    p2 = sub.add_parser('transfer')
    p2.add_argument('--target', required=True)
    p2.add_argument('--city', default='Amsterdam')
    p2.add_argument('--n', default='5,25,50,100,200')
    p2.add_argument('--strategies', default='residual,continue,blend')
    p2.add_argument('--folds', type=int, default=5)
    p2.add_argument('--repeats', type=int, default=2)
    for p in (p1, p2):
        p.add_argument('--models', default='models')
        p.add_argument('--seed', type=int, default=SEED)
    a = ap.parse_args()
    np.random.seed(a.seed)
    run_stage1(a) if a.cmd == 'stage1' else run_transfer(a)
