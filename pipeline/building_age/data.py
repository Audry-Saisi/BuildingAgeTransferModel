"""Raw parquet -> per-pixel annual time-series cube (n_pixels, n_years, 6 bands).

Follows the organisers' Notebook 3: first QA-valid observation per (pixel, year), rows with Blue > 15000
dropped (haze), interior gaps linearly interpolated, edges filled with the nearest observed value.
"""
import numpy as np
import pandas as pd
from pathlib import Path

BANDS = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
CLASS_EVENTS = {'Amsterdam': 1945, 'Madrid': 1960}
BLUE_MAX = 15_000
YEARS = np.arange(1984, 2026)  # 42 annual steps


def load_parquet(path):
    """Read only the columns we need into a dict of numpy arrays."""
    cols = ['year', 'px_key', 'py_key', 'pixel_x', 'pixel_y', 'coverage', 'weighted_mean_year']
    for s in (1, 2, 3):
        cols += [f'{b}_{s}' for b in BANDS] + [f'qa_valid_{s}', f'doy_{s}']
    df = pd.read_parquet(path)
    raw = {}
    for c in cols:
        if c not in df.columns:
            continue
        if c.startswith('qa_valid'):
            raw[c] = df[c].fillna(False).to_numpy().astype(np.int32)
        else:
            raw[c] = df[c].to_numpy(dtype=np.float64 if c in ('year', 'px_key', 'py_key') else np.float32,
                                    na_value=np.nan)
    return raw


def load_bin(directory):
    """Alternative loader for columns pre-converted to raw binary (used where pyarrow is unavailable)."""
    d = Path(directory)
    out = {}
    for f in d.iterdir():
        if f.suffix in ('.f4', '.i4'):
            out[f.stem] = np.fromfile(f, dtype=np.float32 if f.suffix == '.f4' else np.int32)
    return out


def age_class(wmy, city):
    """Class 1-4 from weighted_mean_year with pd.cut-style right-closed bins; 0 where year is missing."""
    ev = CLASS_EVENTS[city]
    y = np.digitize(wmy, [ev, 1984, 2004], right=True) + 1
    return np.where(np.isnan(wmy), 0, y)


def build_cube(raw, city):
    px = raw['px_key'].astype(np.int64)
    py = raw['py_key'].astype(np.int64)
    year = raw['year'].astype(np.int64)
    key = px * 1_000_000 + py
    ukey, pidx = np.unique(key, return_inverse=True)
    P, Y = len(ukey), len(YEARS)
    yidx = np.clip(year - YEARS[0], 0, Y - 1)

    best = np.full((len(year), 6), np.nan, dtype=np.float32)
    for s in (1, 2, 3):
        valid = raw[f'qa_valid_{s}'] == 1
        vals = np.stack([raw[f'{b}_{s}'] for b in BANDS], 1).astype(np.float32)
        take = np.isnan(best[:, 0]) & valid & ~np.isnan(vals).any(1)
        best[take] = vals[take]
    ok = ~np.isnan(best).any(1) & (best[:, 0] <= BLUE_MAX)

    cube = np.full((P, Y, 6), np.nan, dtype=np.float32)
    cube[pidx[ok], yidx[ok]] = best[ok]
    obs = ~np.isnan(cube[:, :, 0])

    wmy = np.full(P, np.nan, np.float32)
    if 'weighted_mean_year' in raw:
        wmy[pidx] = raw['weighted_mean_year']
    keep = obs.any(1)  # pixels with at least one clean observation
    filled = interp_fill(cube[keep])
    return dict(city=city, cube=filled, obs=obs[keep], wmy=wmy[keep], y=age_class(wmy[keep], city),
                px=(ukey // 1_000_000)[keep], py=(ukey % 1_000_000)[keep])


def interp_fill(cube):
    """Linear interpolation along years; nearest observed value at the edges (vectorised)."""
    P, Y, _ = cube.shape
    t = np.arange(Y)
    obs = ~np.isnan(cube[:, :, 0])
    prev = np.maximum.accumulate(np.where(obs, t[None, :], -1), axis=1)
    nxt = np.minimum.accumulate(np.where(obs, t[None, :], Y)[:, ::-1], axis=1)[:, ::-1]
    has_prev, has_next = prev >= 0, nxt < Y
    p_c, n_c = np.clip(prev, 0, Y - 1), np.clip(nxt, 0, Y - 1)
    rows = np.arange(P)[:, None]
    vp, vn = cube[rows, p_c], cube[rows, n_c]
    w = np.where(has_prev & has_next & (n_c > p_c), (t[None, :] - p_c) / np.maximum(n_c - p_c, 1), 0.0)
    w = w[:, :, None].astype(np.float32)
    out = np.where((has_prev & has_next)[:, :, None], vp * (1 - w) + vn * w,
                   np.where(has_prev[:, :, None], vp, vn))
    return out.astype(np.float32)
