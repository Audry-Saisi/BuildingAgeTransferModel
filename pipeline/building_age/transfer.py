"""Stage-2 transfer: adapt the Madrid Stage-1 model to a new city with n labelled pixels per class.

Components
  1. Residual ("offset") logistic regression: logits = log p_Madrid(x) + Z(x) W + b, with an L2 penalty on W.
     Strong penalty  -> stays close to the Madrid model (good with very few labels).
  2. Target-city gradient boosting on [log p_Madrid, predicted year, features] (good with more labels).
  3. Label-free spatial smoothing: each pixel's log-probabilities are blended with the mean of its
     8-connected neighbours' predicted log-probabilities (neighbouring buildings tend to share an age).
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier as HGB

C4 = np.array([1, 2, 3, 4])


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def log_softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


def fit_offset_lr(Z, off, y, lam, maxiter=500):
    n, d = Z.shape
    Y = np.eye(4)[y - 1]

    def fg(p):
        W, b = p[:d * 4].reshape(d, 4), p[d * 4:]
        P = softmax(off + Z @ W + b)
        loss = -np.sum(Y * np.log(P + 1e-12)) / n + 0.5 * lam * np.sum(W ** 2) + 0.5e-3 * np.sum(b ** 2)
        G = (P - Y) / n
        return loss, np.concatenate([(Z.T @ G + lam * W).ravel(), G.sum(0) + 1e-3 * b])

    p = minimize(fg, np.zeros(d * 4 + 4), jac=True, method='L-BFGS-B', options={'maxiter': maxiter}).x
    W, b = p[:d * 4].reshape(d, 4), p[d * 4:]
    return lambda Zq, offq: log_softmax(offq + Zq @ W + b)


def fit_target_hgb(F, y, seed=0):
    m = HGB(max_iter=150, learning_rate=0.05, min_samples_leaf=max(3, len(y) // 40), random_state=seed)
    m.fit(F, y)
    return lambda Fq: np.log(np.clip(m.predict_proba(Fq), 1e-6, 1))


def neighbour_graph(px, py, radius=2):
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(px, py))}
    I, J = [], []
    for i, (a, b) in enumerate(zip(px, py)):
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if dx == 0 and dy == 0:
                    continue
                j = key.get((int(a) + dx, int(b) + dy))
                if j is not None:
                    I.append(i); J.append(j)
    I, J = np.array(I, dtype=np.int64), np.array(J, dtype=np.int64)
    return I, J, np.bincount(I, minlength=len(px))


def smooth(L, graph, beta=2.0, iters=1):
    I, J, deg = graph
    for _ in range(iters):
        S = np.zeros_like(L)
        np.add.at(S, I, L[J])
        L = log_softmax(L + beta * S / np.maximum(deg, 1)[:, None])
    return L


def lam_schedule(n):
    """Penalty for the residual LR as a function of labels per class (chosen on the Amsterdam transfer set)."""
    return LAM_TABLE.get(n, float(np.interp(np.log(n), np.log(list(LAM_TABLE)), list(LAM_TABLE.values()))))


def weight_schedule(n):
    """Weight of the residual LR vs target-city booster in the blend."""
    return W_TABLE.get(n, float(np.interp(np.log(n), np.log(list(W_TABLE)), list(W_TABLE.values()))))


# filled in after tuning (see exp5)
LAM_TABLE = {5: 3.0, 25: 3.0, 50: 0.3, 100: 0.1, 200: 0.1}
W_TABLE = {5: 1.0, 25: 0.7, 50: 0.7, 100: 0.5, 200: 0.3}


def adapt(s, y_s, LP, Z, F, graph, n_per_class, lam=None, w=None, beta=2.0, iters=1, seed=0):
    """Return smoothed log-probabilities for all target pixels.
    s: indices of labelled support pixels; LP: Madrid log-probs; Z: standardised features (target-city stats);
    F: raw features for the booster (already including LP and predicted year)."""
    lam = lam_schedule(n_per_class) if lam is None else lam
    w = weight_schedule(n_per_class) if w is None else w
    L = fit_offset_lr(Z[s], LP[s], y_s, lam)(Z, LP)
    if w < 1:
        L = w * L + (1 - w) * fit_target_hgb(F[s], y_s, seed)(F)
        L = log_softmax(L)
    return smooth(L, graph, beta, iters) if beta > 0 else L
