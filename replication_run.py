import matplotlib; matplotlib.use('Agg')
# ── CONFIGURE THESE PATHS ───────────────────────────────────────────────────
import os
DATA_DIR = os.environ.get('SCPRS_DATA_DIR', 'data')          # Folder containing SCPRS_part_1.csv … SCPRS_part_7.csv
OUT_DIR  = 'repro'  # Where figures and tables will be saved
# ────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import os, json, heapq, time, warnings

warnings.filterwarnings('ignore')
np.random.seed(2024)           # ← CRITICAL: fixes all randomness for exact reproduction
matplotlib.rcParams.update({'font.size': 11, 'axes.titlesize': 12})
os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.time()
def elapsed(): return f"[{time.time()-t0:.0f}s]"

print("✓ Libraries loaded. Ready to run.")
print(f"{elapsed()} Loading 7 CSV parts...")

# ── Price cleaner: handles ($7.00) → -7.0, $1,234.56 → 1234.56 ─────────────
def clean_price(v):
    if pd.isna(v): return np.nan
    v = str(v).strip()
    if v.startswith('(') and v.endswith(')'):
        v = '-' + v[1:-1]          # parenthetical negative = credit note
    try:
        return float(v.replace('$', '').replace(',', '').replace(' ', ''))
    except:
        return np.nan

# ── Load all 7 parts ─────────────────────────────────────────────────────────
import sys; sys.path.insert(0, '.'); from pipeline import _scprs_files
dfs = _scprs_files(DATA_DIR)   # only change to the notebook: accepts 7 parts or the single CSV
raw = pd.concat(dfs, ignore_index=True)
print(f"{elapsed()} Raw rows loaded: {len(raw):,}")

# ── Clean price & remove credits/nulls ───────────────────────────────────────
raw['price'] = raw['Total Price'].apply(clean_price)
raw = raw.dropna(subset=['Supplier Code', 'price'])
raw = raw[raw['price'] > 0].copy()    # remove credit notes (negative prices)

# ── Parse fiscal year: "2012-2013" → 2012 ────────────────────────────────────
raw['fy'] = raw['Fiscal Year'].apply(
    lambda x: int(str(x).split('-')[0]) if pd.notna(x) else np.nan
).astype('Int64')
raw = raw.dropna(subset=['fy'])
raw['fy'] = raw['fy'].astype(int)

# ── Binary procurement flags ──────────────────────────────────────────────────
raw['is_calcard']       = (raw['CalCard'].str.upper() == 'YES').astype(int)
raw['has_lpa']          = raw['LPA Number'].notna().astype(int)

COMPETITIVE_METHODS = {
    'informal competitive', 'formal competitive', 'wsca/coop',
    'statewide contract', 'state programs', 'sb/dvbe option'
}
raw['is_noncompetitive'] = (
    ~raw['Acquisition Method'].str.lower().isin(COMPETITIVE_METHODS)
).astype(int)

print(f"{elapsed()} Clean rows: {len(raw):,}")
print(f"  Fiscal years: {sorted(raw['fy'].unique())}")
print(f"  Unique suppliers: {raw['Supplier Code'].nunique():,}")
print(f"{elapsed()} Engineering supplier-level features...")

g = raw.groupby('Supplier Code')

# ── Base aggregations ─────────────────────────────────────────────────────────
F = pd.DataFrame({
    'total_spend'           : g['price'].sum(),
    'invoice_count'         : g['price'].count(),
    'median_invoice_value'  : g['price'].median(),
    'active_fy_count'       : g['fy'].nunique(),
    'calcard_ratio'         : g['is_calcard'].mean(),
    'category_breadth'      : g['Segment'].nunique(),
    'department_breadth'    : g['Department Name'].nunique(),
    'lpa_ratio'             : g['has_lpa'].mean(),
    'non_competitive_ratio' : g['is_noncompetitive'].mean(),
    'acquisition_diversity' : g['Acquisition Method'].nunique(),
})

# ── Temporal features: spend_growth & spend_volatility_cv ────────────────────
# Pivot annual spend per supplier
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

F['spend_growth']       = annual.apply(calc_growth, axis=1)
F['spend_volatility_cv'] = annual.apply(calc_volatility, axis=1)

print(f"{elapsed()} Raw supplier count (before filter): {len(F):,}")
# ── Apply qualification filter ────────────────────────────────────────────────
F = F.reset_index()
F = F[(F['invoice_count'] >= 10) & (F['total_spend'] >= 5000)].copy()
print(f"{elapsed()} Qualified suppliers (≥10 invoices AND ≥$5k spend): {len(F):,}")

# ── Log-transform skewed features ────────────────────────────────────────────
LOG_COLS = ['total_spend', 'invoice_count', 'median_invoice_value',
            'category_breadth', 'department_breadth', 'acquisition_diversity']
for col in LOG_COLS:
    F[col + '_log'] = np.log1p(F[col])    # log(1+x) handles zero values safely

# ── Define the 12 features used for clustering ────────────────────────────────
FEAT = [
    'total_spend_log', 'invoice_count_log', 'median_invoice_value_log',
    'active_fy_count', 'spend_growth', 'spend_volatility_cv',
    'calcard_ratio', 'category_breadth_log', 'department_breadth_log',
    'lpa_ratio', 'non_competitive_ratio', 'acquisition_diversity_log'
]

# Human-readable names for figures
FEAT_DISPLAY = {
    'total_spend_log'        : 'Total Spend',
    'invoice_count_log'      : 'Invoice Count',
    'median_invoice_value_log': 'Median Invoice Value',
    'active_fy_count'        : 'Active FY Count',
    'spend_growth'           : 'Spend Growth',
    'spend_volatility_cv'    : 'Spend Volatility CV',
    'calcard_ratio'          : 'CalCard Ratio',
    'category_breadth_log'   : 'Category Breadth',
    'department_breadth_log' : 'Dept. Breadth',
    'lpa_ratio'              : 'LPA Ratio',
    'non_competitive_ratio'  : 'Non-Competitive Ratio',
    'acquisition_diversity_log': 'Acquisition Diversity'
}

# ── Handle inf/nan before standardisation ────────────────────────────────────
F = F.replace([np.inf, -np.inf], np.nan)
for col in FEAT:
    F[col] = F[col].fillna(F[col].median())

# ── Extract raw feature matrix ────────────────────────────────────────────────
Xr = F[FEAT].values.copy()

# ── 1-99th percentile clipping (per feature) ─────────────────────────────────
for j in range(Xr.shape[1]):
    lo, hi = np.percentile(Xr[:, j], [1, 99])
    Xr[:, j] = np.clip(Xr[:, j], lo, hi)

# ── Z-score standardisation ───────────────────────────────────────────────────
mu = Xr.mean(0)
sg = Xr.std(0)
sg[sg == 0] = 1           # avoid division by zero for constant features
X = (Xr - mu) / sg        # X is the final standardised matrix used for all clustering

N, D = X.shape
print(f"{elapsed()} Final feature matrix: {N} suppliers × {D} features")
print(f"  Total spend across qualified suppliers: ${F['total_spend'].sum()/1e9:.1f}B")
print(f"{elapsed()} Computing N×N pairwise distance matrix...")

# Vectorised: ||xi - xj||² = ||xi||² + ||xj||² - 2·xi·xjᵀ
Xsq  = (X**2).sum(1)                                      # shape (N,)
DIST = np.sqrt(np.maximum(
    Xsq[:, None] + Xsq[None, :] - 2 * X @ X.T,
    0                                                       # clip numerical negatives
))

print(f"{elapsed()} Distance matrix: {DIST.shape} | {DIST.nbytes//1024//1024} MB")
print(f"  Mean distance: {DIST[np.triu_indices(N,1)].mean():.3f}")
print(f"  Max  distance: {DIST[np.triu_indices(N,1)].max():.3f}")
def silhouette(labels, D=None, X_=None):
    """Silhouette score. Pass precomputed distance matrix D or feature matrix X_."""
    if D is None:
        sq = (X_**2).sum(1)
        D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X_ @ X_.T, 0))
    valid = labels >= 0
    lv, Dv = labels[valid], D[np.ix_(valid, valid)]
    unique_labels = np.unique(lv)
    if len(unique_labels) < 2: return -1.0
    s = np.zeros(len(lv))
    for i, l in enumerate(lv):
        same = lv == l
        same[i] = False
        a = Dv[i, same].mean() if same.any() else 0.0
        b = min(Dv[i, lv == o].mean() for o in unique_labels if o != l)
        mx = max(a, b)
        s[i] = (b - a) / mx if mx > 0 else 0.0
    return float(s.mean())

def dbi(labels, X_=None):
    """Davies-Bouldin Index. Lower is better."""
    if X_ is None: X_ = X
    u = [l for l in np.unique(labels) if l >= 0]
    if len(u) < 2: return 999.0
    C  = np.array([X_[labels == l].mean(0) for l in u])
    s_ = np.array([np.sqrt(((X_[labels == l] - C[i])**2).sum(1)).mean()
                   for i, l in enumerate(u)])
    db = 0.0
    for i in range(len(u)):
        best = 0.0
        for j in range(len(u)):
            if i != j:
                d = np.sqrt(((C[i] - C[j])**2).sum())
                best = max(best, (s_[i] + s_[j]) / d if d > 0 else 999)
        db += best
    return db / len(u)

def chi(labels, X_=None):
    """Calinski-Harabasz Index. Higher is better."""
    if X_ is None: X_ = X
    u = [l for l in np.unique(labels) if l >= 0]
    if len(u) < 2: return 0.0
    n_ = len(X_[labels >= 0]); k = len(u)
    gm  = X_[labels >= 0].mean(0)
    bss = sum((labels == l).sum() * ((X_[labels == l].mean(0) - gm)**2).sum() for l in u)
    wss = sum(((X_[labels == l] - X_[labels == l].mean(0))**2).sum() for l in u)
    return (bss / (k - 1)) / (wss / (n_ - k)) if wss > 0 else 0.0

def ari(a, b):
    """Adjusted Rand Index (corrected for chance agreement)."""
    mask = (np.array(a) >= 0) & (np.array(b) >= 0)
    a_, b_ = np.array(a)[mask], np.array(b)[mask]
    n = len(a_)
    if n < 2: return 0.0
    au, bu = np.unique(a_), np.unique(b_)
    ai, bi = {v: i for i, v in enumerate(au)}, {v: i for i, v in enumerate(bu)}
    C = np.zeros((len(au), len(bu)), np.int64)
    for x, y in zip(a_, b_): C[ai[x], bi[y]] += 1
    sc = int((C * (C - 1) // 2).sum())
    rs = C.sum(1); cs = C.sum(0)
    sa = int((rs * (rs - 1) // 2).sum())
    sb = int((cs * (cs - 1) // 2).sum())
    nc = n * (n - 1) // 2
    exp = sa * sb / nc if nc > 0 else 0
    mx  = (sa + sb) / 2
    denom = mx - exp
    return (sc - exp) / denom if denom else (1.0 if sc == exp else 0.0)

def nmi(a, b):
    """Normalised Mutual Information."""
    mask = (np.array(a) >= 0) & (np.array(b) >= 0)
    a_, b_ = np.array(a)[mask], np.array(b)[mask]
    n = len(a_)
    if n == 0: return 0.0
    au, bu = np.unique(a_), np.unique(b_)
    mi = 0.0
    for x in au:
        for y in bu:
            pab = np.sum((a_ == x) & (b_ == y)) / n
            if pab > 0:
                mi += pab * np.log(pab / (np.sum(a_ == x)/n * np.sum(b_ == y)/n + 1e-10) + 1e-10)
    ha = -sum((np.sum(a_ == x)/n) * np.log(np.sum(a_ == x)/n + 1e-10) for x in au)
    hb = -sum((np.sum(b_ == y)/n) * np.log(np.sum(b_ == y)/n + 1e-10) for y in bu)
    return mi / ((ha + hb) / 2) if (ha + hb) > 0 else 1.0

print("✓ Metric functions defined: silhouette, dbi, chi, ari, nmi")
# ── K-Means with K-Means++ initialisation ────────────────────────────────────
def kmeans(X_, k, n_init=20, max_iter=300, seed=2024):
    rng = np.random.RandomState(seed)
    n = len(X_)
    best_labels, best_inertia = None, np.inf
    for _ in range(n_init):
        # K-Means++ seeding
        idx = [rng.randint(n)]
        for _ in range(k - 1):
            d2 = np.min(((X_[:, None] - X_[idx][None])**2).sum(2), axis=1)
            idx.append(rng.choice(n, p=d2 / d2.sum()))
        C = X_[idx].copy()
        L = np.zeros(n, int)
        for _ in range(max_iter):
            d   = ((X_[:, None] - C[None])**2).sum(2)
            nL  = np.argmin(d, axis=1)
            nC  = np.array([X_[nL == j].mean(0) if (nL == j).any() else C[j]
                            for j in range(k)])
            if np.allclose(C, nC, atol=1e-5): L = nL; break
            C = nC; L = nL
        inertia = sum(((X_[L == j] - C[j])**2).sum()
                      for j in range(k) if (L == j).any())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels  = L.copy()
    return best_labels

# ── DBSCAN with precomputed distance matrix ───────────────────────────────────
def dbscan_from_dist(D_, eps, min_pts):
    n = len(D_)
    labels  = np.full(n, -1, int)      # -1 = noise
    visited = np.zeros(n, bool)
    # Pre-compute all neighbourhoods
    neighbours = [np.where(D_[i] <= eps)[0] for i in range(n)]
    cid = 0
    def expand_cluster(p):
        labels[p] = cid
        queue = list(neighbours[p])
        qi = 0
        while qi < len(queue):
            nb = queue[qi]; qi += 1
            if not visited[nb]:
                visited[nb] = True
                if len(neighbours[nb]) >= min_pts:
                    queue.extend(q for q in neighbours[nb]
                                 if labels[q] == -1 and q not in queue)
            if labels[nb] == -1:
                labels[nb] = cid
    for i in range(n):
        if visited[i]: continue
        visited[i] = True
        if len(neighbours[i]) < min_pts: continue
        expand_cluster(i); cid += 1
    return labels

# ── Gaussian Mixture Model (full covariance, EM) ──────────────────────────────
def gmm(X_, k, max_iter=60, seed=2024, reg=1e-5):
    rng = np.random.RandomState(seed)
    n, d = X_.shape
    # Initialise with K-Means labels
    L0    = kmeans(X_, k, n_init=3, seed=seed)
    means = np.array([X_[L0 == j].mean(0) if (L0 == j).any()
                      else X_[rng.randint(n)] for j in range(k)])
    covs  = np.array([np.cov(X_[L0 == j].T) + reg * np.eye(d)
                      if (L0 == j).sum() > 1 else np.eye(d) for j in range(k)])
    pis   = np.maximum(np.array([(L0 == j).sum() / n for j in range(k)]), 1e-6)
    pis  /= pis.sum()
    def log_prob(X_, m, S):
        Sr = S + reg * np.eye(d)
        try:
            L  = np.linalg.cholesky(Sr)
            ld = 2 * np.log(np.diag(L)).sum()
            z  = np.linalg.solve(L, (X_ - m).T)
            return -0.5 * (d * np.log(2 * np.pi) + ld + (z**2).sum(0))
        except:
            v = np.var(X_, 0) + reg
            return -0.5 * (((X_ - m)**2 / v + np.log(2 * np.pi * v)).sum(1))
    prev = -np.inf
    for _ in range(max_iter):
        lr  = np.column_stack([np.log(pis[j] + 1e-10) + log_prob(X_, means[j], covs[j])
                                for j in range(k)])
        lm  = lr.max(1, keepdims=True)
        resp = np.exp(lr - lm)
        resp = resp / resp.sum(1, keepdims=True)
        resp = np.maximum(resp, 1e-10)
        resp /= resp.sum(1, keepdims=True)
        ll   = (np.log(np.exp(lr - lm).sum(1)) + lm[:, 0]).sum()
        Nk   = resp.sum(0)
        pis  = Nk / n
        means = (resp.T @ X_) / Nk[:, None]
        for j in range(k):
            diff    = X_ - means[j]
            covs[j] = (resp[:, j, None] * diff).T @ diff / Nk[j] + reg * np.eye(d)
        if abs(ll - prev) < 1e-4 * abs(prev + 1e-10): break
        prev = ll
    return resp.argmax(1)

print("✓ K-Means, DBSCAN, GMM defined")
# ── Agglomerative Ward — Lance-Williams vectorised update ─────────────────────
def ward_linkage(X_, k, subsample=900):
    """
    Ward hierarchical clustering via Lance-Williams update (vectorised).
    Subsamples 'subsample' points, clusters them, then assigns all remaining
    points to the nearest centroid.
    """
    n = len(X_)
    MAX = min(n, subsample)
    rng = np.random.RandomState(2024)
    idx = rng.choice(n, MAX, replace=False)
    Xs  = X_[idx]; ns = len(Xs)

    # Initial squared distance matrix for the subsample
    Xssq = (Xs**2).sum(1)
    W2   = np.maximum(Xssq[:, None] + Xssq[None, :] - 2 * Xs @ Xs.T, 0).astype(float)
    np.fill_diagonal(W2, np.inf)

    sizes      = np.ones(ns, int)
    active     = np.ones(ns, bool)
    centers    = Xs.copy()
    membership = [[i] for i in range(ns)]
    n_active   = ns

    while n_active > k:
        act_idx = np.where(active)[0]
        sub_    = W2[np.ix_(act_idx, act_idx)]
        flat    = sub_.argmin()
        bi, bj  = divmod(flat, len(act_idx))
        i, j    = act_idx[bi], act_idx[bj]
        if i > j: i, j = j, i

        ni, nj = sizes[i], sizes[j]; nn = ni + nj
        # Update centroid
        centers[i] = (ni * centers[i] + nj * centers[j]) / nn
        sizes[i]   = nn
        membership[i] = membership[i] + membership[j]
        active[j]  = False

        # Lance-Williams update: d(i+j, l) = (ni+nl)*d(i,l) + (nj+nl)*d(j,l) - nl*d(i,j)
        #                                    ─────────────────────────────────────────────
        #                                                  ni + nj + nl
        for l in act_idx:
            if l != i and l != j:
                nl   = sizes[l]; denom = ni + nj + nl
                W2[i, l] = W2[l, i] = ((ni + nl) * W2[i, l] +
                                        (nj + nl) * W2[j, l] -
                                        nl         * W2[i, j]) / denom
        W2[j, :] = W2[:, j] = np.inf
        n_active -= 1

    # Assign subsample labels
    sub_labels = np.full(ns, -1, int)
    lbl = 0
    for i in range(ns):
        if active[i]:
            for m in membership[i]: sub_labels[m] = lbl
            lbl += 1

    # Assign ALL N suppliers to nearest subsample centroid
    C = np.array([Xs[sub_labels == l].mean(0) for l in range(k)
                  if (sub_labels == l).any()])
    return np.argmin(((X_[:, None] - C[None])**2).sum(2), axis=1)

# ── Spectral Clustering ───────────────────────────────────────────────────────
def spectral(X_, k, subsample=900, seed=2024):
    """
    Spectral clustering: RBF affinity → normalised graph Laplacian →
    top-k eigenvectors → K-Means in spectral embedding space.
    """
    n = len(X_)
    MAX = min(n, subsample)
    rng = np.random.RandomState(seed)
    idx = rng.choice(n, MAX, replace=False)
    Xs  = X_[idx]; ns = len(Xs)

    # RBF kernel: bandwidth = median of per-feature std devs
    sig = np.median(np.std(Xs, 0)); sig = sig if sig > 0 else 1.0
    Xssq = (Xs**2).sum(1)
    d2   = np.maximum(Xssq[:, None] + Xssq[None, :] - 2 * Xs @ Xs.T, 0)
    W    = np.exp(-d2 / (2 * sig**2))
    np.fill_diagonal(W, 0)

    # Normalised Laplacian: L = I - D^{-1/2} W D^{-1/2}
    D_   = W.sum(1)
    Di   = np.where(D_ > 0, 1 / np.sqrt(D_), 0)
    Lsym = np.eye(ns) - Di[:, None] * W * Di[None, :]

    # Bottom-k eigenvectors (smallest eigenvalues)
    evals, evecs = np.linalg.eigh(Lsym)
    V = evecs[:, np.argsort(evals)[:k]]

    # Row-normalise eigenvector matrix
    nrm = np.linalg.norm(V, axis=1, keepdims=True)
    nrm[nrm == 0] = 1
    V = V / nrm

    # K-Means in spectral space
    sl = kmeans(V, k, n_init=10, seed=seed)

    # Map back to original feature space: assign all N to nearest subsample centroid
    C = np.array([Xs[sl == l].mean(0) for l in range(k) if (sl == l).any()])
    return np.argmin(((X_[:, None] - C[None])**2).sum(2), axis=1)

print("✓ Ward linkage, Spectral defined")
# ────────────────────────────────────────────────────────────────────────────
# K-Means K=2
# ────────────────────────────────────────────────────────────────────────────
print(f"{elapsed()} K-Means K=2 (30 inits)...")
km2   = kmeans(X, 2, n_init=30)
sil_2 = silhouette(km2, D=DIST)
dbi_2 = dbi(km2)
chi_2 = chi(km2)
print(f"  Silhouette={sil_2:.3f}  DBI={dbi_2:.3f}  CHI={chi_2:.1f}")
# Expected: Sil≈0.177, DBI≈1.987, CHI≈623.6
# ────────────────────────────────────────────────────────────────────────────
# K-Means K=4  ← primary algorithm for segment profiling
# ────────────────────────────────────────────────────────────────────────────
print(f"{elapsed()} K-Means K=4 (30 inits)...")
km4   = kmeans(X, 4, n_init=30)
sil_4 = silhouette(km4, D=DIST)
dbi_4 = dbi(km4)
chi_4 = chi(km4)
print(f"  Silhouette={sil_4:.3f}  DBI={dbi_4:.3f}  CHI={chi_4:.1f}")
# Expected: Sil≈0.150, DBI≈1.752, CHI≈505.2
# ────────────────────────────────────────────────────────────────────────────
# DBSCAN with automatic eps tuning
# Strategy: use 90th percentile of 5-NN distances as base eps,
# then try multipliers 0.7x … 2.0x → pick lowest that gives 2–15 clusters
# with fewer than 50% noise points.
# ────────────────────────────────────────────────────────────────────────────
print(f"{elapsed()} DBSCAN — eps tuning...")
MIN_PTS  = 5
knn5_dist = np.sort(DIST, axis=1)[:, MIN_PTS]    # 5th-nearest-neighbour distance
eps_base  = float(np.percentile(knn5_dist, 90))   # 90th percentile as base eps
print(f"  Base eps (90th pct of 5-NN): {eps_base:.3f}")

best_eps = eps_base
best_db  = None
for mult in [0.7, 1.0, 1.3, 1.6, 2.0]:
    eps_try = eps_base * mult
    labels_try = dbscan_from_dist(DIST, eps_try, MIN_PTS)
    unique_cl  = np.unique(labels_try)
    n_clusters = len(unique_cl[unique_cl >= 0])
    n_noise    = (labels_try == -1).sum()
    print(f"  eps={eps_try:.3f} (×{mult}): {n_clusters} clusters, {n_noise} noise ({100*n_noise/N:.1f}%)")
    if 2 <= n_clusters <= 15 and n_noise < 0.5 * N:
        best_eps = eps_try; best_db = labels_try; break

if best_db is None:
    best_db = dbscan_from_dist(DIST, eps_base, MIN_PTS)

db_nc  = len(np.unique(best_db[best_db >= 0]))
db_nn  = (best_db == -1).sum()
sil_db = silhouette(best_db, D=DIST)
dbi_db = dbi(best_db)
chi_db = chi(best_db)
print(f"  FINAL eps={best_eps:.3f}: {db_nc} clusters, {db_nn} noise ({100*db_nn/N:.1f}%)")
print(f"  Silhouette={sil_db:.3f}  DBI={dbi_db:.3f}  CHI={chi_db:.1f}")
# Expected: 10 clusters, 628 noise (19.3%), Sil≈0.054
# ────────────────────────────────────────────────────────────────────────────
# GMM with BIC-based K selection (K ∈ {2, 3, 4})
# Lower BIC → better model fit (penalises complexity)
# ────────────────────────────────────────────────────────────────────────────
print(f"{elapsed()} GMM — BIC selection over K=2,3,4...")
best_bic = np.inf
best_gk  = 4
best_gm  = None

for k_ in [2, 3, 4]:
    gm_labels = gmm(X, k_, seed=2024)
    wss = sum(((X[gm_labels == j] - X[gm_labels == j].mean(0))**2).sum()
              for j in range(k_) if (gm_labels == j).any())
    # Approximate BIC: N·log(WSS/N) + K·D·log(N)
    bic = N * np.log(wss / N + 1e-10) + k_ * D * np.log(N)
    print(f"  K={k_}: BIC={bic:.1f}")
    if bic < best_bic:
        best_bic = bic; best_gk = k_; best_gm = gm_labels

sil_gm = silhouette(best_gm, D=DIST)
dbi_gm = dbi(best_gm)
chi_gm = chi(best_gm)
print(f"  Best K={best_gk}: Silhouette={sil_gm:.3f}  DBI={dbi_gm:.3f}  CHI={chi_gm:.1f}")
# Expected: K=4 selected, Sil≈0.093, DBI≈2.543
# ────────────────────────────────────────────────────────────────────────────
# OPTICS — ordering-based density estimation
# Core distance = 5th-nearest-neighbour distance
# Uses a min-heap for efficient reachability updates
# ────────────────────────────────────────────────────────────────────────────
print(f"{elapsed()} OPTICS...")
min_pts  = 5
core_dist = np.sort(DIST, axis=1)[:, min_pts]   # core distance for each point

reach      = np.full(N, np.inf)       # reachability distances
processed  = np.zeros(N, bool)
order      = []

reach[0] = 0
heap = [(0.0, 0)]

while heap:
    rv, p = heapq.heappop(heap)
    if processed[p]: continue
    processed[p] = True
    order.append(p)
    # Reachability of all unprocessed points from p
    ru  = np.maximum(core_dist[p], DIST[p])
    upd = np.where(~processed & (ru < reach))[0]
    for q in upd:
        reach[q] = ru[q]
        heapq.heappush(heap, (reach[q], q))

reach_ord = reach[order]
reach_ord[reach_ord == np.inf] = reach_ord[reach_ord < np.inf].max() * 1.2

# Reachability coefficient of variation: CV > 0.10 → density structure exists
cv_reach = reach_ord.std() / (reach_ord.mean() + 1e-10)
print(f"  Reachability CV={cv_reach:.3f}")

if cv_reach < 0.10:
    # No dominant density structure → OPTICS finds no meaningful clusters
    op_labels = np.zeros(N, int)   # all in one cluster (placeholder)
    op_nc, op_nn = 1, 0
    sil_op = dbi_op = chi_op = None
    op_has_structure = False
    print("  → Low reachability variance: no multi-cluster structure detected")
else:
    # Extract clusters using reachability threshold
    thr   = reach_ord.mean() - 0.3 * reach_ord.std()
    in_cl = reach_ord < thr
    op_labels = np.full(N, -1, int)
    cid = 0; prev = False
    for pos, pt in enumerate(order):
        if in_cl[pos]:
            if not prev: cid += 1
            op_labels[pt] = cid - 1; prev = True
        else: prev = False
    # Remove tiny clusters (< min_pts)
    for cl in np.unique(op_labels[op_labels >= 0]):
        if (op_labels == cl).sum() < min_pts:
            op_labels[op_labels == cl] = -1
    op_nc = len(np.unique(op_labels[op_labels >= 0]))
    op_nn = (op_labels == -1).sum()
    op_has_structure = op_nc >= 2
    sil_op = silhouette(op_labels, D=DIST) if op_has_structure else None
    dbi_op = dbi(op_labels) if op_has_structure else None
    chi_op = chi(op_labels) if op_has_structure else None
    print(f"  → {op_nc} clusters, {op_nn} noise ({100*op_nn/N:.1f}%)")
    if sil_op is not None:
        print(f"  Silhouette={sil_op:.3f}  DBI={dbi_op:.3f}")
# Expected: 11 clusters, 1730 noise (53.3%), Sil≈-0.059
# ────────────────────────────────────────────────────────────────────────────
# Agglomerative Ward K=4
# ────────────────────────────────────────────────────────────────────────────
print(f"{elapsed()} Agglomerative Ward K=4 (subsample=900)...")
agg    = ward_linkage(X, 4, subsample=900)
sil_ag = silhouette(agg, D=DIST)
dbi_ag = dbi(agg)
chi_ag = chi(agg)
print(f"  Silhouette={sil_ag:.3f}  DBI={dbi_ag:.3f}  CHI={chi_ag:.1f}")
# Expected: Sil≈0.212, DBI≈1.527

# ────────────────────────────────────────────────────────────────────────────
# Spectral K=4
# ────────────────────────────────────────────────────────────────────────────
print(f"{elapsed()} Spectral K=4 (subsample=900)...")
sp     = spectral(X, 4, subsample=900)
sil_sp = silhouette(sp, D=DIST)
dbi_sp = dbi(sp)
chi_sp = chi(sp)
print(f"  Silhouette={sil_sp:.3f}  DBI={dbi_sp:.3f}  CHI={chi_sp:.1f}")
# Expected: Sil≈0.281, DBI≈1.398 (best geometric quality)
# ── Print the full algorithm comparison table ─────────────────────────────────
print("\n" + "="*70)
print(f"{'Algorithm':<22} {'Clusters':>8} {'Noise':>10} {'Sil':>7} {'DBI':>7} {'CHI':>8}")
print("-"*70)
rows = [
    ('K-Means K=2',        2,  0,              sil_2,  dbi_2,  chi_2),
    ('K-Means K=4',        4,  0,              sil_4,  dbi_4,  chi_4),
    ('DBSCAN',             db_nc, db_nn,       sil_db, dbi_db, chi_db),
    ('OPTICS',             op_nc, op_nn,       sil_op, dbi_op, chi_op),
    (f'GMM K={best_gk}',  best_gk, 0,         sil_gm, dbi_gm, chi_gm),
    ('Agglomerative K=4',  4,  0,              sil_ag, dbi_ag, chi_ag),
    ('Spectral K=4',       4,  0,              sil_sp, dbi_sp, chi_sp),
]
for name, nc, nn, s, d, c in rows:
    s_str = f"{s:.3f}" if s is not None else "  —  "
    d_str = f"{d:.3f}" if d is not None else "  —  "
    c_str = f"{c:.1f}" if c is not None else "  —  "
    noise_str = f"{nn} ({100*nn/N:.1f}%)" if nn else "0 (0.0%)"
    print(f"{name:<22} {nc:>8} {noise_str:>10} {s_str:>7} {d_str:>7} {c_str:>8}")
print("="*70)
print(f"{elapsed()} Bootstrap stability (30 iterations each)...")

# Define (name, reference_labels, re-run function)
ALGORITHMS = [
    ('KMeans K=2',        km2,     lambda Xs, Di: kmeans(Xs, 2, n_init=10)),
    ('KMeans K=4',        km4,     lambda Xs, Di: kmeans(Xs, 4, n_init=10)),
    ('DBSCAN',            best_db, lambda Xs, Di: dbscan_from_dist(Di, best_eps, 5)),
    ('GMM',               best_gm, lambda Xs, Di: gmm(Xs, best_gk, max_iter=40)),
    ('Agglomerative K=4', agg,     lambda Xs, Di: ward_linkage(Xs, 4, subsample=600)),
    ('Spectral K=4',      sp,      lambda Xs, Di: spectral(Xs, 4, subsample=600)),
]

BOOT = {}
rng_boot = np.random.RandomState(2024)

for name, base_labels, fn in ALGORITHMS:
    base_cls = np.unique(base_labels[base_labels >= 0])
    base_C   = np.array([X[base_labels == l].mean(0) for l in base_cls])
    aris = []
    for it in range(30):
        idx = rng_boot.choice(N, int(N * 0.8), replace=False)
        Xs  = X[idx]
        Di  = DIST[np.ix_(idx, idx)]     # ← slice precomputed matrix (fast!)
        try:
            sub_labels = fn(Xs, Di)
            su = np.unique(sub_labels[sub_labels >= 0])
            if len(su) < 2: aris.append(0.0); continue
            Cs   = np.array([Xs[sub_labels == l].mean(0) for l in su])
            proj = su[np.argmin(((X[:, None] - Cs[None])**2).sum(2), axis=1)]
            aris.append(ari(base_labels, proj))
        except:
            aris.append(0.0)
    BOOT[name] = {'mean_ari': float(np.mean(aris)), 'std_ari': float(np.std(aris))}
    print(f"  {name:<22}: ARI = {np.mean(aris):.3f} ± {np.std(aris):.3f}")

# Expected:
# KMeans K=2: ARI ≈ 0.922 ± 0.060  (most stable)
# KMeans K=4: ARI ≈ 0.637 ± 0.216
# GMM:        ARI ≈ 0.366 ± 0.150  (least stable)
print(f"{elapsed()} Noise injection (20 iterations per level)...")
NOISE = {}

for noise_level in [0.05, 0.10, 0.15, 0.20]:
    rng_n = np.random.RandomState(2024 + int(noise_level * 100))
    sils, aris_n = [], []
    for _ in range(20):
        Xn  = X + rng_n.randn(*X.shape) * noise_level   # add Gaussian noise
        nl  = kmeans(Xn, 4, n_init=5)
        # Compute distance matrix for noisy data (for silhouette)
        Xnsq = (Xn**2).sum(1)
        Dn   = np.sqrt(np.maximum(Xnsq[:, None] + Xnsq[None, :] - 2 * Xn @ Xn.T, 0))
        sils.append(silhouette(nl, D=Dn))
        aris_n.append(ari(km4, nl))
    NOISE[noise_level] = {
        'mean_sil': float(np.mean(sils)),  'std_sil': float(np.std(sils)),
        'mean_ari': float(np.mean(aris_n)), 'std_ari': float(np.std(aris_n))
    }
    print(f"  {int(noise_level*100):3d}%: Sil={np.mean(sils):.3f}±{np.std(sils):.3f}  "
          f"ARI={np.mean(aris_n):.3f}±{np.std(aris_n):.3f}")

# Expected: Silhouette stays ~0.150-0.156 across all levels (very stable)
# ARI degrades: 0.666 at 5%, partially recovers to 0.631 at 20%
print(f"{elapsed()} Feature ablation (remove one feature at a time)...")
ABLATION = {}

for fi, feat_name in enumerate(FEAT):
    Xa   = np.delete(X, fi, axis=1)                  # remove feature fi
    al   = kmeans(Xa, 4, n_init=10)
    Xasq = (Xa**2).sum(1)
    Da   = np.sqrt(np.maximum(Xasq[:, None] + Xasq[None, :] - 2 * Xa @ Xa.T, 0))
    sil_a = silhouette(al, D=Da)
    delta = sil_a - sil_4                            # positive = removing helped
    ABLATION[feat_name] = {'ablated_sil': float(sil_a), 'delta_sil': float(delta)}
    print(f"  -{FEAT_DISPLAY[feat_name]:<28}: Sil={sil_a:.3f}  Δ={delta:+.3f}")

print(f"\nAll deltas positive: {all(v['delta_sil'] > 0 for v in ABLATION.values())}")
# Expected: ALL features have positive Δ (removing any feature improves Sil)
# Largest: active_fy_count (Δ≈+0.047), smallest: invoice_count_log (Δ≈+0.006)
# ── Kruskal-Wallis H-statistic ────────────────────────────────────────────────
def kruskal_wallis(groups):
    all_vals = np.concatenate(groups)
    n        = len(all_vals)
    ranks    = np.argsort(np.argsort(all_vals)).astype(float) + 1
    idx = 0; H = 0
    for g in groups:
        ng = len(g)
        H += ng * (ranks[idx:idx+ng].mean() - (n+1)/2)**2
        idx += ng
    return 12 / (n * (n+1)) * H

# ── Cohen's d (pooled standard deviation) ────────────────────────────────────
def cohen_d(a, b):
    ps = np.sqrt(((len(a)-1)*a.std()**2 + (len(b)-1)*b.std()**2) / (len(a)+len(b)-2))
    return abs(a.mean() - b.mean()) / ps if ps > 0 else 0.0

print(f"{elapsed()} Kruskal-Wallis & Cohen's d for each feature (K-Means K=4)...")
STAT = {}
cluster_ids = np.unique(km4)

print(f"\n{'Feature':<30} {'H':>8} {'max d':>8} {'Effect'}")
print("-"*60)
for fi, feat_name in enumerate(FEAT):
    groups  = [X[km4 == l, fi] for l in cluster_ids]
    H       = kruskal_wallis(groups)
    max_d   = max(cohen_d(X[km4 == cluster_ids[i], fi],
                          X[km4 == cluster_ids[j], fi])
                  for i in range(len(cluster_ids))
                  for j in range(i+1, len(cluster_ids)))
    effect  = 'large' if max_d >= 0.8 else ('medium' if max_d >= 0.5 else 'small')
    STAT[feat_name] = {'H': float(H), 'max_cohen_d': float(max_d)}
    print(f"  {FEAT_DISPLAY[feat_name]:<28} {H:>8.1f} {max_d:>8.2f}  {effect}")

# Expected: calcard_ratio: H≈1601, d≈10.67 (highest discrimination)
# ── NMI cross-algorithm agreement matrix ─────────────────────────────────────
print(f"{elapsed()} NMI matrix (6×6)...")
ALG_NAMES  = ['KMeans K=2', 'KMeans K=4', 'DBSCAN', 'GMM', 'Agglomerative K=4', 'Spectral K=4']
ALG_LABELS = {'KMeans K=2': km2, 'KMeans K=4': km4, 'DBSCAN': best_db,
               'GMM': best_gm, 'Agglomerative K=4': agg, 'Spectral K=4': sp}

NMI_MAT = np.zeros((6, 6))
for i, a in enumerate(ALG_NAMES):
    for j, b in enumerate(ALG_NAMES):
        NMI_MAT[i, j] = nmi(ALG_LABELS[a], ALG_LABELS[b])

print("\nNMI Matrix (off-diagonal pairwise agreements):")
header = ''.join(f"{n[:8]:>10}" for n in ALG_NAMES)
print(f"{'':>22}{header}")
for i, a in enumerate(ALG_NAMES):
    row = ''.join(f"{NMI_MAT[i,j]:>10.3f}" for j in range(6))
    print(f"  {a:<20}{row}")

# Expected: max off-diagonal NMI ≈ 0.494 (KMeans K=2 vs Agglomerative)
print(f"{elapsed()} PCA...")
cov_mat    = np.cov(X.T)
eigenvals, eigenvecs = np.linalg.eigh(cov_mat)
# Sort descending
eigenvals  = eigenvals[::-1]
eigenvecs  = eigenvecs[:, ::-1]
cum_var    = np.cumsum(eigenvals) / eigenvals.sum()

nc_80 = int(np.argmax(cum_var >= 0.80) + 1)
nc_90 = int(np.argmax(cum_var >= 0.90) + 1)
print(f"  Components for 80% variance: {nc_80}")
print(f"  Components for 90% variance: {nc_90}")
print(f"  PC1+PC2 cumulative variance: {cum_var[1]:.1%}")

# 2D projection for visualisation
X2 = X @ eigenvecs[:, :2]

# Expected: nc_80=7, nc_90=9, PC1+PC2≈42.8%
print(f"{elapsed()} Cluster profiling...")
PROF = {}
for lbl in sorted(np.unique(km4)):
    mask = km4 == lbl
    sv   = F['total_spend'].values[mask]
    p = {
        'n_suppliers'       : int(mask.sum()),
        'pct_suppliers'     : float(100 * mask.sum() / N),
        'pct_total_spend'   : float(100 * sv.sum() / F['total_spend'].sum()),
        'median_total_spend': float(np.median(sv)),
    }
    for col in ['invoice_count', 'active_fy_count', 'category_breadth',
                'department_breadth', 'lpa_ratio', 'non_competitive_ratio', 'calcard_ratio']:
        if col in F.columns:
            p[f'median_{col}'] = float(np.median(F[col].values[mask]))
    PROF[int(lbl)] = p

# Name clusters by descending median spend
spend_rank = sorted(PROF, key=lambda l: PROF[l]['median_total_spend'], reverse=True)
SEG_NAMES  = {
    spend_rank[0]: 'Strategic Suppliers',
    spend_rank[1]: 'Core Suppliers',
    spend_rank[2]: 'Preferred Suppliers',
    spend_rank[3]: 'Transactional Suppliers',
}

print(f"\n{'Segment':<28} {'N':>6} {'% Sup':>7} {'Med. Spend':>14} {'% Spend':>8} {'CalCard':>8} {'NonComp':>8}")
print("-"*85)
for lbl in spend_rank:
    p = PROF[lbl]
    cc = p.get('median_calcard_ratio', 0)
    nc = p.get('median_non_competitive_ratio', 0)
    print(f"  {SEG_NAMES[lbl]:<26} {p['n_suppliers']:>6} {p['pct_suppliers']:>7.1f}% "
          f"  ${p['median_total_spend']:>12,.0f} {p['pct_total_spend']:>7.1f}% "
          f"  {cc:>7.2f}  {nc:>7.2f}")
# Colour palette (matches the paper figures)
COLORS = ['#2C5F8A', '#E87722', '#2E8B57', '#8B2252', '#5B4A3F', '#1B7B8A', '#7B3F00']
ALG_ORDER  = ['KMeans K=2','KMeans K=4','DBSCAN','OPTICS',f'GMM K={best_gk}','Agglomerative K=4','Spectral K=4']
ALG_LABELS_SHORT = ['K-Means\nK=2','K-Means\nK=4','DBSCAN','OPTICS',f'GMM\nK={best_gk}','Agglom.\nK=4','Spectral\nK=4']

# Map algorithm name to result dicts
RES = {
    'KMeans K=2':        {'n_clusters': 2,       'n_noise': 0,     'silhouette': sil_2,  'dbi': dbi_2,  'chi': chi_2},
    'KMeans K=4':        {'n_clusters': 4,       'n_noise': 0,     'silhouette': sil_4,  'dbi': dbi_4,  'chi': chi_4},
    'DBSCAN':            {'n_clusters': db_nc,   'n_noise': db_nn, 'silhouette': sil_db, 'dbi': dbi_db, 'chi': chi_db},
    'OPTICS':            {'n_clusters': op_nc,   'n_noise': op_nn, 'silhouette': sil_op, 'dbi': dbi_op, 'chi': chi_op},
    f'GMM K={best_gk}':  {'n_clusters': best_gk, 'n_noise': 0,     'silhouette': sil_gm, 'dbi': dbi_gm, 'chi': chi_gm},
    'Agglomerative K=4': {'n_clusters': 4,       'n_noise': 0,     'silhouette': sil_ag, 'dbi': dbi_ag, 'chi': chi_ag},
    'Spectral K=4':      {'n_clusters': 4,       'n_noise': 0,     'silhouette': sil_sp, 'dbi': dbi_sp, 'chi': chi_sp},
}
print("✓ Figure setup ready")
# ── Figure 1: Six-algorithm comparison (Sil / DBI / CHI) ─────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(f'Six-Algorithm Evaluation — SCPRS Government Procurement Dataset\n({N:,} suppliers, {D} features, FY2012–2015)',
             fontsize=12, fontweight='bold')
metrics = [
    ([RES[a]['silhouette'] or 0 for a in ALG_ORDER], 'Silhouette Score\n(higher = better)', '%.3f'),
    ([RES[a]['dbi']        or 0 for a in ALG_ORDER], 'Davies-Bouldin Index\n(lower = better)',   '%.2f'),
    ([RES[a]['chi']        or 0 for a in ALG_ORDER], 'Calinski-Harabasz Index\n(higher = better)', '%.0f'),
]
for ax, (vals, title, fmt) in zip(axes, metrics):
    bars = ax.bar(range(len(ALG_ORDER)), vals, color=COLORS[:len(ALG_ORDER)], alpha=0.85, edgecolor='white')
    ax.set_xticks(range(len(ALG_ORDER)))
    ax.set_xticklabels(ALG_LABELS_SHORT, fontsize=8)
    ax.set_title(title)
    mx = max(v for v in vals if v)
    ax.set_ylim(0, mx * 1.25 if mx > 0 else 1)
    for bar, val in zip(bars, vals):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + mx*0.03,
                    fmt % val, ha='center', va='bottom', fontsize=7.5, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig1_six_algorithm_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Fig 1 saved")
# ── Figure 2: Bootstrap stability (horizontal bar chart) ─────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
boot_names = ['KMeans K=2','KMeans K=4','DBSCAN','GMM','Agglomerative K=4','Spectral K=4']
means_ = [BOOT[k]['mean_ari'] for k in boot_names]
stds_  = [BOOT[k]['std_ari']  for k in boot_names]
labels_ = [f'K-Means K=2', 'K-Means K=4', 'DBSCAN', f'GMM K={best_gk}', 'Agglomerative K=4', 'Spectral K=4']

ax.barh(range(6), means_, xerr=stds_, color=COLORS[:6], alpha=0.85, capsize=5, height=0.6)
ax.axvline(0.8, color='red', ls='--', alpha=0.7, lw=1.5, label='Stability threshold (ARI=0.80)')
ax.set_yticks(range(6)); ax.set_yticklabels(labels_)
ax.set_xlabel('Adjusted Rand Index (mean ± std)')
ax.set_title('Bootstrap Clustering Stability (30 iter, 80% subsample)', fontweight='bold')
ax.legend(fontsize=9); ax.set_xlim(0, 1.15)
for i, (m, s) in enumerate(zip(means_, stds_)):
    ax.text(m + s + 0.01, i, f'{m:.3f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig2_bootstrap_stability.png', dpi=150, bbox_inches='tight')
plt.show(); print("Fig 2 saved")
# ── Figure 3: Noise injection ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
nls   = sorted(NOISE.keys())
npcts = [int(nl*100) for nl in nls]
for ax, (vk, ek, ylabel, title) in zip(axes, [
    ('mean_sil', 'std_sil', 'Silhouette Score',  'Silhouette Under Noise (K-Means K=4)'),
    ('mean_ari', 'std_ari', 'ARI vs Baseline',   'Cluster Stability Under Noise'),
]):
    vs = [NOISE[nl][vk] for nl in nls]
    es = [NOISE[nl][ek] for nl in nls]
    ax.plot(npcts, vs, 'o-', color=COLORS[0], lw=2, ms=8, mfc='white', mew=2)
    ax.fill_between(npcts, [v-e for v,e in zip(vs,es)], [v+e for v,e in zip(vs,es)],
                    alpha=0.2, color=COLORS[0])
    ax.set_xlabel('Noise Level (%)'); ax.set_ylabel(ylabel); ax.set_title(title, fontweight='bold')
    ax.set_xticks(npcts); ax.set_xticklabels([f'{p}%' for p in npcts])
    ax.grid(True, alpha=0.3); ax.set_ylim(0, max(vs)*1.25 if max(vs) > 0 else 1)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig3_noise_injection.png', dpi=150, bbox_inches='tight')
plt.show(); print("Fig 3 saved")
# ── Figure 4: Feature ablation ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
pairs = sorted([(ABLATION[f]['delta_sil'], FEAT_DISPLAY.get(f, f)) for f in FEAT])
deltas, fnames = zip(*pairs)
colors_ = [COLORS[1] if d < 0 else COLORS[2] for d in deltas]
ax.barh(range(len(fnames)), deltas, color=colors_, alpha=0.85)
ax.axvline(0, color='black', lw=0.8)
ax.set_yticks(range(len(fnames))); ax.set_yticklabels(fnames, fontsize=9)
ax.set_xlabel('ΔSilhouette (ablated − baseline)')
ax.set_title('Feature Ablation — K-Means K=4\n(positive = removing feature improves Silhouette → adds noise)',
             fontweight='bold', fontsize=10)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig4_feature_ablation.png', dpi=150, bbox_inches='tight')
plt.show(); print("Fig 4 saved")
# ── Figure 5: PCA scatter (K-Means K=4 and DBSCAN) ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
pc1_var = 100 * eigenvals[0] / eigenvals.sum()
pc2_var = 100 * eigenvals[1] / eigenvals.sum()
for ax, la, nm in [(axes[0], km4, 'K-Means K=4'), (axes[1], best_db, 'DBSCAN')]:
    for l in sorted(np.unique(la)):
        mask_ = la == l
        if l == -1:
            ax.scatter(X2[mask_, 0], X2[mask_, 1], alpha=0.3, s=15,
                       color='lightgray', label=f'Noise ({mask_.sum()})')
        else:
            lname = SEG_NAMES.get(l, f'Cluster {l+1} ({mask_.sum()})') if nm == 'K-Means K=4' \
                    else f'Cluster {l+1} ({mask_.sum()})'
            ax.scatter(X2[mask_, 0], X2[mask_, 1], alpha=0.55, s=20,
                       color=COLORS[l % len(COLORS)], label=lname)
    ax.set_xlabel(f'PC1 ({pc1_var:.1f}% var)')
    ax.set_ylabel(f'PC2 ({pc2_var:.1f}% var)')
    ax.set_title(f'{nm} (PCA projection)', fontweight='bold')
    ax.legend(fontsize=8, markerscale=1.5)
plt.suptitle('SCPRS Government Procurement Supplier Segmentation', fontsize=12, y=1.01)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig5_pca_clusters.png', dpi=150, bbox_inches='tight')
plt.show(); print("Fig 5 saved")
# ── Figure 6: Cluster feature profiles (box plots) ───────────────────────────
profile_feats = [
    ('total_spend',           'Total Spend ($)'),
    ('invoice_count',         'Invoice Count'),
    ('active_fy_count',       'Active FY Count'),
    ('category_breadth',      'Category Breadth'),
    ('department_breadth',    'Dept. Breadth'),
    ('non_competitive_ratio', 'Non-Competitive Ratio'),
    ('lpa_ratio',             'LPA Ratio'),
]
seg_order = [spend_rank[0], spend_rank[1], spend_rank[2], spend_rank[3]]  # Strategic→Transactional
seg_labels = [SEG_NAMES[l] for l in seg_order]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
for pi, (pf, pn) in enumerate(profile_feats):
    ax = axes[pi]
    if pf in F.columns:
        vals_ = [F[pf].values[km4 == l] for l in seg_order]
        bp = ax.boxplot(vals_, labels=seg_labels, patch_artist=True, notch=False, showfliers=False)
        for patch, c in zip(bp['boxes'], COLORS):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        ax.set_title(pn, fontweight='bold', fontsize=9)
        ax.tick_params(axis='x', labelsize=7, rotation=25)
axes[-1].axis('off')
plt.suptitle('Cluster Feature Profiles — K-Means K=4 (SCPRS Dataset)',
             fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig6_cluster_profiles.png', dpi=150, bbox_inches='tight')
plt.show(); print("Fig 6 saved")
# ── Figure 7: NMI heatmap ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
short6 = ['K-Means\nK=2','K-Means\nK=4','DBSCAN',f'GMM\nK={best_gk}','Agglom.\nK=4','Spectral\nK=4']
im = ax.imshow(NMI_MAT, cmap='Blues', vmin=0, vmax=1)
plt.colorbar(im, ax=ax, label='NMI')
ax.set_xticks(range(6)); ax.set_yticks(range(6))
ax.set_xticklabels(short6, fontsize=9); ax.set_yticklabels(short6, fontsize=9)
ax.set_title('Cross-Algorithm Agreement (NMI) — SCPRS Dataset', fontweight='bold')
for i in range(6):
    for j in range(6):
        ax.text(j, i, f'{NMI_MAT[i,j]:.2f}', ha='center', va='center',
                fontsize=9, color='white' if NMI_MAT[i,j] > 0.5 else 'black')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig7_nmi_heatmap.png', dpi=150, bbox_inches='tight')
plt.show(); print("Fig 7 saved")
# ── Figure 8: Statistical validation (K-W H and Cohen's d) ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
stat_sorted = sorted([(STAT[f]['H'], STAT[f]['max_cohen_d'], FEAT_DISPLAY.get(f, f))
                       for f in FEAT], key=lambda x: -x[0])
Hs, ds, fns = zip(*stat_sorted)

axes[0].barh(range(len(fns)), Hs, color=COLORS[0], alpha=0.8)
axes[0].set_yticks(range(len(fns))); axes[0].set_yticklabels(fns, fontsize=9)
axes[0].set_xlabel('Kruskal-Wallis H')
axes[0].set_title('Feature Discriminability (K-Means K=4)', fontweight='bold')

d_colors = [COLORS[1] if d >= 0.8 else (COLORS[2] if d >= 0.5 else COLORS[4]) for d in ds]
axes[1].barh(range(len(fns)), ds, color=d_colors, alpha=0.8)
axes[1].axvline(0.8, color='red',    ls='--', alpha=0.7, lw=1.5, label='Large (d=0.8)')
axes[1].axvline(0.5, color='orange', ls='--', alpha=0.7, lw=1.5, label='Medium (d=0.5)')
axes[1].set_yticks(range(len(fns))); axes[1].set_yticklabels(fns, fontsize=9)
axes[1].set_xlabel("Max Pairwise Cohen's d")
axes[1].set_title('Effect Size (K-Means K=4)', fontweight='bold')
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig8_statistical_validation.png', dpi=150, bbox_inches='tight')
plt.show(); print("Fig 8 saved")
# ── Figure 9: OPTICS reachability plot ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(range(len(order)), reach_ord, color=COLORS[0], lw=0.8, alpha=0.8)
ax.axhline(reach_ord.mean(), color='red', ls='--', lw=1.5, alpha=0.7, label='Mean reachability')
ax.fill_between(range(len(order)), 0, reach_ord, alpha=0.15, color=COLORS[0])
ax.set_xlabel('OPTICS ordering')
ax.set_ylabel('Reachability distance')
ax.set_title('OPTICS Reachability Plot — SCPRS Dataset\n(flat profile → no density-separated cluster structure)',
             fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig9_optics_reachability.png', dpi=150, bbox_inches='tight')
plt.show(); print("Fig 9 saved")
# ── Table 1: Algorithm comparison ────────────────────────────────────────────
t1_rows = [
    {'Algorithm': a,
     'Clusters':  RES[a]['n_clusters'],
     'Noise':     f"{RES[a]['n_noise']} ({100*RES[a]['n_noise']/N:.1f}%)" if RES[a]['n_noise'] else '0 (0.0%)',
     'Silhouette': f"{RES[a]['silhouette']:.3f}" if RES[a]['silhouette'] is not None else '—',
     'DBI':        f"{RES[a]['dbi']:.2f}"         if RES[a]['dbi']        is not None else '—',
     'CHI':        f"{RES[a]['chi']:.1f}"         if RES[a]['chi']        is not None else '—',
     'Boot. ARI':  f"{BOOT.get(a, {}).get('mean_ari', 0):.3f}" if a in BOOT else '—'}
    for a in list(RES.keys())
]
t1 = pd.DataFrame(t1_rows)
t1.to_csv(f'{OUT_DIR}/table1_algorithm_comparison.csv', index=False)
print("Table 1 (Algorithm Comparison):")
print(t1.to_string(index=False))

# ── Table 2: Cluster profiles ─────────────────────────────────────────────────
t2_rows = []
for lbl in spend_rank:
    p = PROF[lbl]
    t2_rows.append({
        'Segment'     : SEG_NAMES[lbl],
        'N'           : p['n_suppliers'],
        '% Suppliers' : f"{p['pct_suppliers']:.1f}%",
        'Med. Spend'  : f"${p['median_total_spend']:,.0f}",
        '% Spend'     : f"{p['pct_total_spend']:.1f}%",
        'Med. Invoices': f"{p.get('median_invoice_count', 0):.0f}",
        'Active FYs'  : f"{p.get('median_active_fy_count', 0):.1f}",
        'Dept. Breadth': f"{p.get('median_department_breadth', 0):.1f}",
        'Non-Comp.'   : f"{p.get('median_non_competitive_ratio', 0):.2f}",
        'CalCard'     : f"{p.get('median_calcard_ratio', 0):.2f}",
    })
t2 = pd.DataFrame(t2_rows)
t2.to_csv(f'{OUT_DIR}/table2_cluster_profiles.csv', index=False)
print("\nTable 2 (Cluster Profiles):")
print(t2.to_string(index=False))

# ── Table 3: Noise injection ──────────────────────────────────────────────────
t3 = pd.DataFrame([{
    'Noise': f"{int(nl*100)}%",
    'Mean Sil': f"{NOISE[nl]['mean_sil']:.3f}",
    '±Sil':     f"{NOISE[nl]['std_sil']:.3f}",
    'Mean ARI': f"{NOISE[nl]['mean_ari']:.3f}",
    '±ARI':     f"{NOISE[nl]['std_ari']:.3f}",
} for nl in sorted(NOISE)])
t3.to_csv(f'{OUT_DIR}/table3_noise_injection.csv', index=False)
print("\nTable 3 (Noise Injection):")
print(t3.to_string(index=False))
# ── Final summary printout ────────────────────────────────────────────────────
print("\n" + "="*65)
print("REPLICATION COMPLETE")
print("="*65)
print(f"Dataset  : {N:,} suppliers | {D} features | FY{sorted(raw['fy'].unique())}")
print(f"Total spend (qualified): ${F['total_spend'].sum()/1e9:.1f}B")
print()
print("Algorithm Results:")
print(f"  K-Means K=2     : Sil={sil_2:.3f}  DBI={dbi_2:.3f}  CHI={chi_2:.1f}  BootARI={BOOT['KMeans K=2']['mean_ari']:.3f}")
print(f"  K-Means K=4     : Sil={sil_4:.3f}  DBI={dbi_4:.3f}  CHI={chi_4:.1f}  BootARI={BOOT['KMeans K=4']['mean_ari']:.3f}")
print(f"  DBSCAN          : Sil={sil_db:.3f}  DBI={dbi_db:.3f}  {db_nc} clusters  {db_nn} noise  BootARI={BOOT['DBSCAN']['mean_ari']:.3f}")
print(f"  OPTICS          : {op_nc} clusters  {op_nn} noise  (no dominant partition)")
print(f"  GMM K={best_gk}          : Sil={sil_gm:.3f}  DBI={dbi_gm:.3f}  BootARI={BOOT['GMM']['mean_ari']:.3f}")
print(f"  Agglomerative K4: Sil={sil_ag:.3f}  DBI={dbi_ag:.3f}  BootARI={BOOT['Agglomerative K=4']['mean_ari']:.3f}")
print(f"  Spectral K=4    : Sil={sil_sp:.3f}  DBI={dbi_sp:.3f}  BootARI={BOOT['Spectral K=4']['mean_ari']:.3f}  ← best geometric quality")
print()
print(f"PCA: {nc_80} components for 80% variance, PC1+PC2 = {cum_var[1]:.1%}")
print(f"Most discriminating feature: calcard_ratio (H={STAT['calcard_ratio']['H']:.1f}, d={STAT['calcard_ratio']['max_cohen_d']:.2f})")
print(f"Max cross-algorithm NMI: {NMI_MAT[np.triu_indices(6,1)].max():.3f}")
print()
print(f"All outputs saved to: {OUT_DIR}/")
print(f"Total runtime: {elapsed()}")

import pickle
pickle.dump({k:v for k,v in globals().items() if k in ['F','X','Xr','FEAT','km2','km4','best_db','best_gm','agg','sp','op_labels','BOOT','NOISE','ABLATION','STAT','PROF','SEG_NAMES','spend_rank','eigenvals','eigenvecs','cum_var','NMI_MAT','eps_base','best_eps','cv_reach','best_gk','mu','sg']},open('repro/state.pkl','wb'))
