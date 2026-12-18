# Verbatim copy of code cells 13 and 14 of SCPRS_Replication.ipynb (K-Means, DBSCAN, GMM, Ward, Spectral).
# Kept as a module so validation scripts can reuse the original implementations exactly.
import numpy as np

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
