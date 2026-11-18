"""Glue: raw data -> features -> Stage-1 outputs -> Stage-2 adaptation."""
import pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from .data import build_cube
from .features import pixel_features
from .transfer import neighbour_graph, adapt, C4

FEATURE_VERSION = 'rich178+nb1_v1'


def city_table(raw, city):
    """Per-pixel features + labels for one city."""
    d = build_cube(raw, city)
    X, names = pixel_features(d)
    return dict(X=X, names=names, y=d['y'], wmy=d['wmy'], px=d['px'], py=d['py'], city=city)


def train_stage1(T, seed=0, with_regressor=True):
    """Stage 1 on the source city: age-class classifier + construction-year regressor."""
    clf = HistGradientBoostingClassifier(max_iter=300, class_weight='balanced', random_state=seed)
    reg = HistGradientBoostingRegressor(max_iter=300, random_state=seed)
    m = T['y'] > 0
    clf.fit(T['X'][m], T['y'][m])
    if with_regressor:
        reg.fit(T['X'][m], T['wmy'][m])
    return dict(clf=clf, reg=reg, feature_names=T['names'], feature_version=FEATURE_VERSION,
                source_city=T['city'])


def save_stage1(model, path):
    with open(path, 'wb') as f:
        pickle.dump(model, f)


def load_stage1(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


class TargetCity:
    """Everything Stage 2 needs about the target city that does not depend on labels."""

    def __init__(self, T, stage1):
        X = T['X']
        self.T = T
        self.LP = np.log(np.clip(stage1['clf'].predict_proba(X), 1e-4, 1))   # Madrid log-probabilities
        self.yhat = stage1['reg'].predict(X)                                  # Madrid-predicted year
        # standardised with target-city statistics (unlabelled pixels only -> no label leakage)
        self.Z = StandardScaler().fit_transform(np.hstack([X, self.yhat[:, None]]))
        self.F = np.hstack([self.LP, self.yhat[:, None], X])
        self.graph = neighbour_graph(T['px'], T['py'], radius=2)

    def zero_shot(self):
        return C4[self.LP.argmax(1)]

    def adapt(self, support_idx, n_per_class, seed=0, **kw):
        """Fit Stage 2 on labelled support pixels; returns log-probabilities for all pixels."""
        return adapt(support_idx, self.T['y'][support_idx], self.LP, self.Z, self.F, self.graph,
                     n_per_class, seed=seed, **kw)


def sample_support(y, pool, n, rng):
    """n labelled pixels per class drawn from `pool` (indices)."""
    s = []
    for c in C4:
        cand = pool[y[pool] == c]
        s.append(rng.choice(cand, min(n, len(cand)), replace=False))
    return np.concatenate(s)
