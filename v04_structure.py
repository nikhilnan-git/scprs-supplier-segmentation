# Validation/extension cells on the notebook's standardized matrix X (no raw data needed):
#  (a) K selection sweep K=1..9: Silhouette, DBI, CHI, subsampling ARI stability, gap statistic
#  (b) permutation null for Silhouette (features permuted independently)
#  (c) cluster-wise Jaccard stability (Hennig 2007, subsampling variant) and per-supplier
#      assignment consistency for the reference K-Means K=4 partition
#  (d) tested feature reduction: correlation/VIF, PCA-7, VIF-reduced set
import pickle, json, itertools, numpy as np, sys, time
sys.path.insert(0, '.')
from pipeline import kmeans, ari, silhouette, dbi, chi, dist_matrix, FEAT
t0 = time.time()
S = pickle.load(open('repro/state.pkl', 'rb'))
X = S['X']; km4 = S['km4']; N, Dd = X.shape
SEG = S['SEG_NAMES']; seg_short = {l: SEG[l].split()[0] for l in SEG}
OUT = {}

def subsample_stability(Xm, k, ref, iters=30, seed=2024, n_init=10):
    rng = np.random.RandomState(seed); aris = []
    n = len(Xm)
    for _ in range(iters):
        idx = rng.choice(n, int(n * 0.8), replace=False)
        Xs = Xm[idx]
        sl = kmeans(Xs, k, n_init=n_init)
        su = np.unique(sl)
        Cs = np.array([Xs[sl == l].mean(0) for l in su])
        proj = su[np.argmin(((Xm[:, None] - Cs[None]) ** 2).sum(2), axis=1)]
        aris.append(ari(ref, proj))
    return float(np.mean(aris)), float(np.std(aris))

def perm_null_sil(Xm, k, B=20, seed=7):
    rng = np.random.RandomState(seed); vals = []
    for b in range(B):
        Xp = np.column_stack([rng.permutation(Xm[:, j]) for j in range(Xm.shape[1])])
        lp = kmeans(Xp, k, n_init=10)
        vals.append(silhouette(lp, dist_matrix(Xp)))
    return float(np.mean(vals)), float(np.std(vals))

# ---------- (a)+(b) K sweep ----------
DIST = dist_matrix(X)
ev, evec = np.linalg.eigh(np.cov(X.T)); evec = evec[:, ::-1]
Xrot = X @ evec
lo, hi = Xrot.min(0), Xrot.max(0)
B = 20
rngg = np.random.RandomState(99)
refsets = [rngg.uniform(lo, hi, size=Xrot.shape) @ evec.T for _ in range(B)]
sweep = {}
for k in range(1, 10):
    if k == 1:
        W = ((X - X.mean(0)) ** 2).sum()
        Wref = [((R - R.mean(0)) ** 2).sum() for R in refsets]
        sweep[k] = {'logW': float(np.log(W)), 'logWref_mean': float(np.mean(np.log(Wref))),
                    'logWref_sd': float(np.std(np.log(Wref)))}
        continue
    L, C, W = kmeans(X, k, n_init=30, return_centers=True)
    Wref = [kmeans(R, k, n_init=5, return_centers=True)[2] for R in refsets]
    row = {'logW': float(np.log(W)), 'logWref_mean': float(np.mean(np.log(Wref))),
           'logWref_sd': float(np.std(np.log(Wref)))}
    if k <= 8:
        row.update({'sil': silhouette(L, DIST), 'dbi': dbi(L, X), 'chi': chi(L, X),
                    'min_size': int(np.bincount(L).min())})
        row['stab_mean'], row['stab_sd'] = subsample_stability(X, k, L)
        row['null_sil_mean'], row['null_sil_sd'] = perm_null_sil(X, k)
    sweep[k] = row
    print(f'[{time.time()-t0:.0f}s] K={k}', {a: round(b, 3) for a, b in row.items()}, flush=True)
for k in sweep:
    sweep[k]['gap'] = sweep[k]['logWref_mean'] - sweep[k]['logW']
    sweep[k]['s_k'] = sweep[k]['logWref_sd'] * np.sqrt(1 + 1 / B)
gap_choice = next((k for k in range(1, 9) if sweep[k]['gap'] >= sweep[k + 1]['gap'] - sweep[k + 1]['s_k']), None)
OUT['k_sweep'] = sweep; OUT['gap_choice'] = gap_choice
print('gap statistic choice:', gap_choice, flush=True)

# ---------- (c) cluster-wise Jaccard + per-supplier consistency, K=4 reference ----------
ITER = 100
rng = np.random.RandomState(2024)
ref_ids = np.unique(km4)
jac = {l: [] for l in ref_ids}
agree = np.zeros(N);
perms = list(itertools.permutations(range(4)))
for it in range(ITER):
    idx = rng.choice(N, int(N * 0.8), replace=False)
    Xs = X[idx]; sl = kmeans(Xs, 4, n_init=10)
    for l in ref_ids:
        A = set(np.where(km4[idx] == l)[0])
        best = 0.0
        for m in np.unique(sl):
            Bm = set(np.where(sl == m)[0])
            j = len(A & Bm) / len(A | Bm)
            best = max(best, j)
        jac[l].append(best)
    su = np.unique(sl)
    Cs = np.array([Xs[sl == m].mean(0) for m in su])
    proj = np.argmin(((X[:, None] - Cs[None]) ** 2).sum(2), axis=1)
    # best one-to-one matching of projected clusters to reference clusters
    best_p, best_hit = None, -1
    for p in perms:
        hit = sum(((proj == m) & (km4 == ref_ids[p[m]])).sum() for m in range(len(su)))
        if hit > best_hit: best_hit, best_p = hit, p
    mapped = np.array([ref_ids[best_p[m]] for m in proj])
    agree += (mapped == km4)
agree /= ITER
OUT['jaccard'] = {seg_short[l]: {'mean': float(np.mean(jac[l])), 'sd': float(np.std(jac[l])),
                                 'p10': float(np.percentile(jac[l], 10))} for l in ref_ids}
OUT['assign_consistency'] = {seg_short[l]: {'mean': float(agree[km4 == l].mean()),
                                            'share_ge_0.9': float((agree[km4 == l] >= 0.9).mean()),
                                            'share_lt_0.6': float((agree[km4 == l] < 0.6).mean())}
                             for l in ref_ids}
OUT['assign_consistency_all'] = {'share_ge_0.9': float((agree >= 0.9).mean()),
                                 'share_lt_0.6': float((agree < 0.6).mean()),
                                 'mean': float(agree.mean())}
np.save('out_agree.npy', agree)
print(f'[{time.time()-t0:.0f}s] Jaccard', OUT['jaccard'], OUT['assign_consistency'], OUT['assign_consistency_all'], flush=True)

# ---------- (d) feature reduction tested ----------
R = np.corrcoef(X.T)
vif = np.diag(np.linalg.inv(R))
OUT['vif'] = dict(zip(FEAT, map(float, vif)))
pairs = [(FEAT[i], FEAT[j], float(R[i, j])) for i in range(Dd) for j in range(i + 1, Dd) if abs(R[i, j]) >= 0.6]
OUT['high_corr_pairs'] = pairs
print('VIF', {k: round(v, 2) for k, v in OUT['vif'].items()}); print('|r|>=0.6', pairs, flush=True)
# VIF-reduced: iteratively drop the highest-VIF feature while max VIF > 5
keep = list(range(Dd))
while True:
    Rk = np.corrcoef(X[:, keep].T); vk = np.diag(np.linalg.inv(Rk))
    if vk.max() <= 5: break
    keep.pop(int(vk.argmax()))
vif_set = [FEAT[i] for i in keep]
variants = {'all12': X, 'pca7': X @ evec[:, :7]}
if len(keep) < Dd: variants['vif_reduced'] = X[:, keep]
OUT['vif_reduced_features'] = vif_set
fs = {}
for name, Xm in variants.items():
    L = kmeans(Xm, 4, n_init=30)
    Dm = dist_matrix(Xm)
    s = silhouette(L, Dm)
    nm, nsd = perm_null_sil(Xm, 4)
    st, stsd = subsample_stability(Xm, 4, L)
    fs[name] = {'dims': int(Xm.shape[1]), 'sil': s, 'null_sil': nm, 'null_sd': nsd,
                'excess_sil': s - nm, 'stab': st, 'stab_sd': stsd, 'ari_vs_ref': ari(km4, L)}
    print(f'[{time.time()-t0:.0f}s] {name}', {a: round(b, 3) for a, b in fs[name].items()}, flush=True)
OUT['feature_reduction'] = fs
json.dump(OUT, open('out_v04.json', 'w'), indent=1, default=float)
print('done', time.time() - t0)
