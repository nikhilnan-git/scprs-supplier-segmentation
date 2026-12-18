# Validation module: reusable copy of the replication notebook's data cleaning (cell 3),
# feature engineering (cell 5) and filtering/standardization (cell 7), plus its K-Means,
# silhouette, DBI, CHI and ARI functions (cells 11, 13). Logic is copied verbatim; only
# wrapped in functions so it can be applied to subsets (e.g., fiscal-year windows).
import numpy as np
import pandas as pd

import os

def _scprs_files(data_dir, **kw):
    """Read the SCPRS extract: SCPRS_part_1..7.csv if present, else the single CSV from data.ca.gov."""
    import glob as _g
    parts = sorted(_g.glob(f'{data_dir}/SCPRS_part_*.csv'), key=lambda p: int(p.rsplit('_', 1)[1].split('.')[0]))
    if not parts:
        parts = sorted(_g.glob(f'{data_dir}/*.csv'))
        if len(parts) != 1:
            raise FileNotFoundError(f'Put SCPRS_part_1..7.csv or the single purchase-order CSV in {data_dir}')
    return [pd.read_csv(p, low_memory=False, **kw) for p in parts]

DATA_DIR = os.environ.get('SCPRS_DATA_DIR', 'data')

COMPETITIVE_METHODS = {
    'informal competitive', 'formal competitive', 'wsca/coop',
    'statewide contract', 'state programs', 'sb/dvbe option'
}

FEAT = [
    'total_spend_log', 'invoice_count_log', 'median_invoice_value_log',
    'active_fy_count', 'spend_growth', 'spend_volatility_cv',
    'calcard_ratio', 'category_breadth_log', 'department_breadth_log',
    'lpa_ratio', 'non_competitive_ratio', 'acquisition_diversity_log'
]
LOG_COLS = ['total_spend', 'invoice_count', 'median_invoice_value',
            'category_breadth', 'department_breadth', 'acquisition_diversity']

KEEP = ['Total Price', 'Supplier Code', 'Fiscal Year', 'CalCard', 'LPA Number',
        'Acquisition Method', 'Acquisition Type', 'Segment', 'Segment Title',
        'Department Name', 'Supplier Qualifications', 'Supplier Zip Code',
        'Sub-Acquisition Method', 'Purchase Date']


def clean_price(v):
    if pd.isna(v): return np.nan
    v = str(v).strip()
    if v.startswith('(') and v.endswith(')'):
        v = '-' + v[1:-1]
    try:
        return float(v.replace('$', '').replace(',', '').replace(' ', ''))
    except:
        return np.nan


def load_raw(competitive=COMPETITIVE_METHODS, usecols=KEEP):
    dfs = _scprs_files(DATA_DIR, usecols=usecols)
    raw = pd.concat(dfs, ignore_index=True)
    n_raw = len(raw)
    raw['price'] = raw['Total Price'].apply(clean_price)
    raw = raw.dropna(subset=['Supplier Code', 'price'])
    raw = raw[raw['price'] > 0].copy()
    raw['fy'] = raw['Fiscal Year'].apply(
        lambda x: int(str(x).split('-')[0]) if pd.notna(x) else np.nan).astype('Int64')
    raw = raw.dropna(subset=['fy'])
    raw['fy'] = raw['fy'].astype(int)
    raw['is_calcard'] = (raw['CalCard'].str.upper() == 'YES').astype(int)
    raw['has_lpa'] = raw['LPA Number'].notna().astype(int)
    set_competitive(raw, competitive)
    return raw, n_raw


def set_competitive(raw, competitive):
    raw['is_noncompetitive'] = (~raw['Acquisition Method'].str.lower().isin(competitive)).astype(int)


def build_features(raw, min_inv=10, min_spend=5000):
    """Cells 5 and 7 of the notebook. Returns (F, X, Xr, mu, sg)."""
    g = raw.groupby('Supplier Code')
    F = pd.DataFrame({
        'total_spend': g['price'].sum(),
        'invoice_count': g['price'].count(),
        'median_invoice_value': g['price'].median(),
        'active_fy_count': g['fy'].nunique(),
        'calcard_ratio': g['is_calcard'].mean(),
        'category_breadth': g['Segment'].nunique(),
        'department_breadth': g['Department Name'].nunique(),
        'lpa_ratio': g['has_lpa'].mean(),
        'non_competitive_ratio': g['is_noncompetitive'].mean(),
        'acquisition_diversity': g['Acquisition Method'].nunique(),
    })
    annual = raw.groupby(['Supplier Code', 'fy'])['price'].sum().unstack(fill_value=0)

    def calc_growth(row):
        nonzero = row[row > 0]
        if len(nonzero) >= 2:
            return (nonzero.iloc[-1] - nonzero.iloc[0]) / nonzero.iloc[0]
        return 0.0

    def calc_volatility(row):
        nonzero = row[row > 0]
        if len(nonzero) >= 2 and nonzero.mean() > 0:
            return nonzero.std() / nonzero.mean()
        return 0.0

    F['spend_growth'] = annual.apply(calc_growth, axis=1)
    F['spend_volatility_cv'] = annual.apply(calc_volatility, axis=1)
    F = F.reset_index()
    F = F[(F['invoice_count'] >= min_inv) & (F['total_spend'] >= min_spend)].copy()
    for col in LOG_COLS:
        F[col + '_log'] = np.log1p(F[col])
    F = F.replace([np.inf, -np.inf], np.nan)
    for col in FEAT:
        F[col] = F[col].fillna(F[col].median())
    Xr = F[FEAT].values.copy()
    for j in range(Xr.shape[1]):
        lo, hi = np.percentile(Xr[:, j], [1, 99])
        Xr[:, j] = np.clip(Xr[:, j], lo, hi)
    mu = Xr.mean(0); sg = Xr.std(0); sg[sg == 0] = 1
    X = (Xr - mu) / sg
    return F, X, Xr, mu, sg


# ---- Notebook cell 13: K-Means++ (verbatim) ----
def kmeans(X_, k, n_init=20, max_iter=300, seed=2024, return_centers=False):
    rng = np.random.RandomState(seed)
    n = len(X_)
    best_labels, best_inertia, best_C = None, np.inf, None
    for _ in range(n_init):
        idx = [rng.randint(n)]
        for _ in range(k - 1):
            d2 = np.min(((X_[:, None] - X_[idx][None])**2).sum(2), axis=1)
            idx.append(rng.choice(n, p=d2 / d2.sum()))
        C = X_[idx].copy()
        L = np.zeros(n, int)
        for _ in range(max_iter):
            d = ((X_[:, None] - C[None])**2).sum(2)
            nL = np.argmin(d, axis=1)
            nC = np.array([X_[nL == j].mean(0) if (nL == j).any() else C[j] for j in range(k)])
            if np.allclose(C, nC, atol=1e-5): L = nL; break
            C = nC; L = nL
        inertia = sum(((X_[L == j] - C[j])**2).sum() for j in range(k) if (L == j).any())
        if inertia < best_inertia:
            best_inertia = inertia; best_labels = L.copy(); best_C = C.copy()
    if return_centers:
        return best_labels, best_C, best_inertia
    return best_labels


def dist_matrix(X_):
    sq = (X_**2).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X_ @ X_.T, 0))


# ---- Notebook cell 11 metrics; silhouette vectorized but mathematically identical ----
def silhouette(labels, D):
    valid = labels >= 0
    lv, Dv = labels[valid], D[np.ix_(valid, valid)]
    u = np.unique(lv)
    if len(u) < 2: return -1.0
    n = len(lv)
    sums = np.stack([Dv[:, lv == l].sum(1) for l in u], 1)   # n x k
    cnt = np.array([(lv == l).sum() for l in u])
    li = np.searchsorted(u, lv)
    own_cnt = cnt[li] - 1
    a = np.where(own_cnt > 0, sums[np.arange(n), li] / np.maximum(own_cnt, 1), 0.0)
    means = sums / cnt[None, :]
    means[np.arange(n), li] = np.inf
    b = means.min(1)
    mx = np.maximum(a, b)
    s = np.where(mx > 0, (b - a) / mx, 0.0)
    return float(s.mean())


def silhouette_samples(labels, D):
    lv = labels
    u = np.unique(lv); n = len(lv)
    sums = np.stack([D[:, lv == l].sum(1) for l in u], 1)
    cnt = np.array([(lv == l).sum() for l in u])
    li = np.searchsorted(u, lv)
    own_cnt = cnt[li] - 1
    a = np.where(own_cnt > 0, sums[np.arange(n), li] / np.maximum(own_cnt, 1), 0.0)
    means = sums / cnt[None, :]
    means[np.arange(n), li] = np.inf
    b = means.min(1)
    mx = np.maximum(a, b)
    return np.where(mx > 0, (b - a) / mx, 0.0)


def dbi(labels, X_):
    u = [l for l in np.unique(labels) if l >= 0]
    if len(u) < 2: return 999.0
    C = np.array([X_[labels == l].mean(0) for l in u])
    s_ = np.array([np.sqrt(((X_[labels == l] - C[i])**2).sum(1)).mean() for i, l in enumerate(u)])
    db = 0.0
    for i in range(len(u)):
        best = 0.0
        for j in range(len(u)):
            if i != j:
                d = np.sqrt(((C[i] - C[j])**2).sum())
                best = max(best, (s_[i] + s_[j]) / d if d > 0 else 999)
        db += best
    return db / len(u)


def chi(labels, X_):
    u = [l for l in np.unique(labels) if l >= 0]
    if len(u) < 2: return 0.0
    n_ = len(X_[labels >= 0]); k = len(u)
    gm = X_[labels >= 0].mean(0)
    bss = sum((labels == l).sum() * ((X_[labels == l].mean(0) - gm)**2).sum() for l in u)
    wss = sum(((X_[labels == l] - X_[labels == l].mean(0))**2).sum() for l in u)
    return (bss / (k - 1)) / (wss / (n_ - k)) if wss > 0 else 0.0


def ari(a, b):
    a = np.asarray(a); b = np.asarray(b)
    mask = (a >= 0) & (b >= 0)
    a_, b_ = a[mask], b[mask]
    n = len(a_)
    if n < 2: return 0.0
    au, ai = np.unique(a_, return_inverse=True)
    bu, bi = np.unique(b_, return_inverse=True)
    C = np.zeros((len(au), len(bu)), np.int64)
    np.add.at(C, (ai, bi), 1)
    sc = int((C * (C - 1) // 2).sum())
    rs = C.sum(1); cs = C.sum(0)
    sa = int((rs * (rs - 1) // 2).sum()); sb = int((cs * (cs - 1) // 2).sum())
    nc = n * (n - 1) // 2
    exp = sa * sb / nc if nc > 0 else 0
    mx = (sa + sb) / 2
    denom = mx - exp
    return (sc - exp) / denom if denom else (1.0 if sc == exp else 0.0)


# ---- Validation statistics (not in the notebook) ----
def rankdata_avg(x):
    """Average ranks with ties (1-based)."""
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    ranks = np.empty(len(x), float)
    i = 0; n = len(x)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def chi2_sf(x, k):
    """Survival function of chi-square(k) via the regularized upper incomplete gamma.
    Returns (p, log10 p) so very small p-values can be reported."""
    import math
    a = k / 2.0; z = x / 2.0
    if z <= 0: return 1.0, 0.0
    # continued fraction for Q(a,z) (Numerical Recipes gcf), valid for z > a+1
    if z < a + 1:
        # series for P(a,z)
        s = 1.0 / a; term = s; ap = a
        for _ in range(10000):
            ap += 1; term *= z / ap; s += term
            if abs(term) < abs(s) * 1e-15: break
        logP = math.log(s) - z + a * math.log(z) - math.lgamma(a)
        P = math.exp(logP); Q = 1 - P
        return Q, (math.log10(Q) if Q > 0 else -float('inf'))
    tiny = 1e-300
    b = z + 1 - a; c = 1 / tiny; d = 1 / b; h = d
    for i in range(1, 10000):
        an = -i * (i - a); b += 2
        d = an * d + b; d = tiny if abs(d) < tiny else d
        c = b + an / c; c = tiny if abs(c) < tiny else c
        d = 1 / d; delta = d * c; h *= delta
        if abs(delta - 1) < 1e-15: break
    logQ = math.log(h) - z + a * math.log(z) - math.lgamma(a)
    return math.exp(logQ), logQ / math.log(10)


def kruskal_tie_corrected(groups):
    allv = np.concatenate(groups); n = len(allv)
    r = rankdata_avg(allv)
    H = 0.0; idx = 0
    for g in groups:
        ng = len(g); H += ng * (r[idx:idx + ng].mean() - (n + 1) / 2) ** 2; idx += ng
    H = 12 / (n * (n + 1)) * H
    _, counts = np.unique(allv, return_counts=True)
    C = 1 - ((counts ** 3 - counts).sum()) / (n ** 3 - n)
    Hc = H / C if C > 0 else H
    p, lp = chi2_sf(Hc, len(groups) - 1)
    return Hc, p, lp
