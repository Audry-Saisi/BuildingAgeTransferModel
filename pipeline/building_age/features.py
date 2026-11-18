"""Feature engineering on the (P, Y, 6) gap-filled cube."""
import numpy as np
from .data import BANDS, YEARS

IDX = ['NDVI', 'NDBI', 'UI', 'MNDWI', 'BSI']
EPS = 1e-6


def add_indices(cube):
    B, G, R, N, S1, S2 = [cube[:, :, i] for i in range(6)]
    nd = lambda a, b: (a - b) / (a + b + EPS)
    ind = np.stack([nd(N, R), nd(S1, N), nd(S2, N), nd(G, S1),
                    ((S1 + R) - (N + B)) / ((S1 + R) + (N + B) + EPS)], -1)
    return np.concatenate([cube, ind], -1).astype(np.float32)  # (P,Y,11)


CH = BANDS + IDX
EARLY = YEARS <= 2003
LATE = YEARS >= 2004


def baseline_features(d):
    """The 60 features of Notebook 3."""
    c = add_indices(d['cube'])
    f, names = [], []
    def add(a, n): f.append(a); names.extend(n)
    add(c.mean(1), [f'{x}_mean' for x in CH])
    add(c.std(1, ddof=1), [f'{x}_std' for x in CH])
    b = c[:, :, :6]
    add(b[:, EARLY].mean(1), [f'{x}_early_mean' for x in BANDS])
    add(b[:, EARLY].std(1, ddof=1), [f'{x}_early_std' for x in BANDS])
    add(b[:, LATE].mean(1), [f'{x}_late_mean' for x in BANDS])
    add(b[:, LATE].std(1, ddof=1), [f'{x}_late_std' for x in BANDS])
    dd = np.diff(b, axis=1)
    add(dd.mean(1), [f'd_{x}_mean' for x in BANDS])
    add(dd.std(1, ddof=1), [f'd_{x}_std' for x in BANDS])
    obs = d['obs']
    add(np.stack([obs[:, EARLY].any(1), obs[:, LATE].any(1)], 1).astype(np.float32), ['has_early', 'has_late'])
    return np.concatenate(f, 1).astype(np.float32), names


def city_year_normalise(c):
    """Remove each city-year's spectral level: subtract the across-pixel median of that year and divide by the
    city's overall robust spread. Removes sensor / atmosphere / illumination / city-climate offsets while keeping
    each pixel's position relative to its own city."""
    med = np.median(c, axis=0, keepdims=True)                     # (1,Y,C)
    z = c - med
    q75, q25 = np.percentile(z.reshape(-1, c.shape[2]), [75, 25], axis=0)
    return (z / (q75 - q25 + EPS)).astype(np.float32)


def step_fit(s, min_seg=3):
    """Best single change-point (mean-shift) per pixel and channel, vectorised.
    s: (P,Y,C). Returns year index, shift (after-before), SSE reduction fraction."""
    P, Y, C = s.shape
    cs = np.cumsum(s, 1, dtype=np.float64)
    tot = cs[:, -1:]
    sst = ((s - s.mean(1, keepdims=True)) ** 2).sum(1)  # (P,C)
    ks = np.arange(min_seg, Y - min_seg + 1)               # split before index k
    n1 = ks[None, :, None].astype(np.float64)
    n2 = Y - n1
    S1 = cs[:, ks - 1]
    S2 = tot - S1
    gain = S1 ** 2 / n1 + S2 ** 2 / n2 - tot ** 2 / Y      # SSE reduction for each split
    best = gain.argmax(1)                                    # (P,C)
    g = np.take_along_axis(gain, best[:, None], 1)[:, 0]
    k = ks[best]
    m1 = np.take_along_axis(S1, best[:, None], 1)[:, 0] / k
    m2 = np.take_along_axis(S2, best[:, None], 1)[:, 0] / (Y - k)
    return k.astype(np.float32), (m2 - m1).astype(np.float32), (g / (sst + 1e-9)).astype(np.float32)


def slope(s):
    t = (np.arange(s.shape[1]) - (s.shape[1] - 1) / 2).astype(np.float32)
    return np.einsum('pyc,y->pc', s, t) / (t ** 2).sum()


def rich_features(d, normalise=True, channels=None):
    """Temporal features on the (optionally city-year-normalised) series."""
    c = add_indices(d['cube'])
    if normalise:
        c = city_year_normalise(c)
    ch = CH if channels is None else channels
    sel = [CH.index(x) for x in ch]
    c = c[:, :, sel]
    f, names = [], []
    def add(a, n): f.append(a.astype(np.float32)); names.extend(n)
    add(c.mean(1), [f'{x}_mean' for x in ch])
    add(c.std(1), [f'{x}_std' for x in ch])
    add(np.median(c, 1), [f'{x}_med' for x in ch])
    # per-period means (4 periods)
    periods = [(1984, 1993), (1994, 2003), (2004, 2013), (2014, 2025)]
    for a, b in periods:
        m = (YEARS >= a) & (YEARS <= b)
        add(c[:, m].mean(1), [f'{x}_m{a}' for x in ch])
    add(c[:, LATE].mean(1) - c[:, EARLY].mean(1), [f'{x}_late_minus_early' for x in ch])
    add(slope(c), [f'{x}_slope' for x in ch])
    dd = np.diff(c, axis=1)
    add(dd.std(1), [f'd_{x}_std' for x in ch])
    add(np.abs(dd).max(1), [f'd_{x}_absmax' for x in ch])
    add(YEARS[1:][np.abs(dd).argmax(1)].astype(np.float32), [f'd_{x}_argmax_year' for x in ch])
    k, shift, gain = step_fit(c)
    add(YEARS[0] + k, [f'{x}_cp_year' for x in ch])
    add(shift, [f'{x}_cp_shift' for x in ch])
    add(gain, [f'{x}_cp_gain' for x in ch])
    # consensus change-point year across channels weighted by gain
    w = gain / (gain.sum(1, keepdims=True) + 1e-9)
    add(((YEARS[0] + k) * w).sum(1, keepdims=True), ['cp_year_consensus'])
    add(gain.mean(1, keepdims=True), ['cp_gain_mean'])
    # annual-series residual noise after the step model (instability)
    add(np.abs(dd).mean(1), [f'd_{x}_absmean' for x in ch])
    return np.concatenate(f, 1), names


def neighbourhood(px, py, X, radius=1):
    """Mean of X over each pixel's spatial neighbours (square window) among the dataset pixels.
    Uses spectra only, never labels. Pixels without neighbours get their own values."""
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(px, py))}
    S = np.zeros(X.shape, dtype=np.float64)
    cnt = np.zeros(len(px))
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            idx = np.array([key.get((int(a) + dx, int(b) + dy), -1) for a, b in zip(px, py)])
            ok = idx >= 0
            S[ok] += X[idx[ok]]
            cnt[ok] += 1
    return np.where(cnt[:, None] > 0, S / np.maximum(cnt, 1)[:, None], X).astype(np.float32)


def pixel_features(d):
    """Final feature set: 178 temporal features + their 8-neighbour means (356 total)."""
    Xr, names = rich_features(d, normalise=False)
    Xn = neighbourhood(d['px'], d['py'], Xr, radius=1)
    return np.hstack([Xr, Xn]), names + [f'nb_{n}' for n in names]
