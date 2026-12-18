# Validation/extension cells:
#  (a) partition-based algorithm comparison at K=6 (notebook implementations, same protocol)
#  (b) out-of-time predictive validity: features FY2012-13 + FY2013-14 -> outcomes FY2014-15
#  (c) segment migration between overlapping two-year windows
#  (d) sensitivity: qualification thresholds; refined non-competitive definition; SB/DVBE option
import pickle, json, numpy as np, pandas as pd, sys, time, json as _j
sys.path.insert(0, '.')
from pipeline import (load_raw, build_features, kmeans, ari, silhouette, dbi, chi, dist_matrix,
                      FEAT, set_competitive, COMPETITIVE_METHODS)
t0 = time.time()
S = pickle.load(open('repro/state.pkl', 'rb'))
X = S['X']; F0 = S['F'].reset_index(drop=True); km4 = S['km4']
k6 = np.load('out_k6.npy'); N = len(X)
OUT = {}

# ---------- (a) algorithm comparison at K=6 using notebook code ----------
nb = _j.load(open('SCPRS_Replication.ipynb'))
ns = {'np': np}
for ci in (13, 14):
    exec(''.join(nb['cells'][ci]['source']), ns)
gmm_nb, ward_nb, spectral_nb, kmeans_nb = ns['gmm'], ns['ward_linkage'], ns['spectral'], ns['kmeans']
DIST = dist_matrix(X)
algos = {
    'K-Means': (lambda Xm: kmeans_nb(Xm, 6, n_init=30), lambda Xs: kmeans_nb(Xs, 6, n_init=10)),
    'GMM': (lambda Xm: gmm_nb(Xm, 6, seed=2024), lambda Xs: gmm_nb(Xs, 6, max_iter=40)),
    'Agglomerative Ward': (lambda Xm: ward_nb(Xm, 6, subsample=900), lambda Xs: ward_nb(Xs, 6, subsample=600)),
    'Spectral': (lambda Xm: spectral_nb(Xm, 6, subsample=900), lambda Xs: spectral_nb(Xs, 6, subsample=600)),
}
comp = {}
for name, (full_fn, sub_fn) in algos.items():
    L = full_fn(X)
    rng = np.random.RandomState(2024); aris = []
    for _ in range(30):
        idx = rng.choice(N, int(N * 0.8), replace=False); Xs = X[idx]
        sl = sub_fn(Xs); su = np.unique(sl)
        if len(su) < 2: aris.append(0.0); continue
        Cs = np.array([Xs[sl == l].mean(0) for l in su])
        proj = su[np.argmin(((X[:, None] - Cs[None]) ** 2).sum(2), axis=1)]
        aris.append(ari(L, proj))
    sizes = np.bincount(L)
    comp[name] = {'sil': silhouette(L, DIST), 'dbi': dbi(L, X), 'chi': chi(L, X), 'stab': float(np.mean(aris)),
                  'stab_sd': float(np.std(aris)), 'min_size': int(sizes[sizes > 0].min()), 'n_clusters': int((sizes > 0).sum()),
                  'ari_vs_kmeans6': ari(k6, L)}
    print(f'[{time.time()-t0:.0f}s] K=6 {name}', {a: round(b, 3) for a, b in comp[name].items()}, flush=True)
OUT['algo_k6'] = comp

# ---------- helpers ----------
raw, _ = load_raw()
def name_by_centroids(C):
    return {}
def window_features(fys, raw_=raw, **kw):
    return build_features(raw_[raw_['fy'].isin(fys)], **kw)
def abc_classes(spend):
    o = np.argsort(-spend); cum = np.cumsum(spend[o]) / spend.sum(); prev = np.r_[0, cum[:-1]]
    c = np.empty(len(spend), object); c[o] = np.where(prev < 0.8, 'A', np.where(prev < 0.95, 'B', 'C')); return c
def quantile_groups(v, q):
    r = pd.Series(v).rank(method='first'); return pd.qcut(r, q, labels=False).values
def cv_group_mean(groups, y, folds=10, seed=2024, binary=False):
    """10-fold CV prediction of y by training-fold group means (fallback: training mean)."""
    rng = np.random.RandomState(seed); idx = rng.permutation(len(y)); fold = np.empty(len(y), int)
    fold[idx] = np.arange(len(y)) % folds
    g = pd.Series(groups).astype(str).values; pred = np.empty(len(y))
    for f in range(folds):
        tr = fold != f; te = ~tr
        m = pd.Series(y[tr]).groupby(g[tr]).mean(); base = y[tr].mean()
        pred[te] = pd.Series(g[te]).map(m).fillna(base).values
    if binary:
        brier = np.mean((pred - y) ** 2); brier0 = np.mean((y.mean() - y) ** 2)
        return {'brier': float(brier), 'brier_skill': float(1 - brier / brier0)}
    sse = ((y - pred) ** 2).sum(); sst = ((y - y.mean()) ** 2).sum()
    return {'cv_r2': float(1 - sse / sst)}

# ---------- (b) out-of-time predictive validity ----------
Ft, Xt, Xrt, mut, sgt = window_features([2012, 2013])
Ft = Ft.reset_index(drop=True)
lt6 = kmeans(Xt, 6, n_init=30); lt4 = kmeans(Xt, 4, n_init=30)
fy14 = raw[raw['fy'] == 2014]
o_sp = fy14.groupby('Supplier Code')['price'].sum()
o_nc = fy14.groupby('Supplier Code')['is_noncompetitive'].mean()
o_cnt = fy14.groupby('Supplier Code')['price'].size()
sc = Ft['Supplier Code']
y_ret = sc.map(o_sp).fillna(0).gt(0).astype(float).values
y_lsp = np.log1p(sc.map(o_sp).fillna(0).values)
y_lcnt = np.log1p(sc.map(o_cnt).fillna(0).values)
ret_mask = y_ret == 1
y_nc = sc.map(o_nc).values
win_spend = Ft['total_spend'].values
groupings = {
    'ABC (3 classes)': abc_classes(win_spend),
    'Spend quartiles': quantile_groups(win_spend, 4),
    'Spend sextiles': quantile_groups(win_spend, 6),
    'K-Means K=4': lt4,
    'K-Means K=6': lt6,
}
groupings['Spend sextiles x K=6'] = np.array([f'{a}_{b}' for a, b in zip(groupings['Spend sextiles'], lt6)])
groupings['Spend sextiles x K=4'] = np.array([f'{a}_{b}' for a, b in zip(groupings['Spend sextiles'], lt4)])
pv = {}
for gname, g in groupings.items():
    pv[gname] = {'retention': cv_group_mean(g, y_ret, binary=True),
                 'log_spend': cv_group_mean(g, y_lsp),
                 'log_orders': cv_group_mean(g, y_lcnt),
                 'noncomp_share_retained': cv_group_mean(g[ret_mask], y_nc[ret_mask])}
    print(gname, pv[gname], flush=True)
OUT['oot'] = {'n_train_suppliers': int(len(Ft)), 'retention_rate': float(y_ret.mean()), 'predictive': pv,
              'ari_train6_vs_full6': None}
# by-segment outcome table for the training-window K=6 (named later by matching to full-period centroids)
C_full = np.array([X[k6 == l].mean(0) for l in range(6)])
# map window segments to full-period segments through common suppliers (majority vote)
common = Ft['Supplier Code'].isin(F0['Supplier Code']).values
full_lab = pd.Series(k6, index=F0['Supplier Code'])
ct = pd.crosstab(lt6[common], full_lab.reindex(Ft.loc[common, 'Supplier Code']).values)
OUT['oot']['crosstab_train6_full6'] = ct.to_dict('index')
OUT['oot']['ari_train6_vs_full6'] = ari(lt6[common], full_lab.reindex(Ft.loc[common, 'Supplier Code']).values)
OUT['oot']['ari_train4_vs_full4'] = ari(lt4[common], pd.Series(km4, index=F0['Supplier Code']).reindex(Ft.loc[common, 'Supplier Code']).values)
seg_tab = pd.DataFrame({'seg': lt6, 'ret': y_ret, 'lsp': y_lsp, 'sp14': sc.map(o_sp).fillna(0).values,
                        'win_spend': win_spend, 'nc14': y_nc, 'nc_win': Ft['non_competitive_ratio'].values})
g = seg_tab.groupby('seg')
OUT['oot']['by_segment'] = pd.DataFrame({'n': g.size(), 'retention': g['ret'].mean(),
                                         'median_fy14_spend_retained': seg_tab[seg_tab.ret == 1].groupby('seg')['sp14'].median(),
                                         'fy14_spend_B': g['sp14'].sum() / 1e9, 'window_spend_B': g['win_spend'].sum() / 1e9,
                                         'median_nc_window': g['nc_win'].median(),
                                         'median_nc_fy14': seg_tab[seg_tab.ret == 1].groupby('seg')['nc14'].median()}).round(4).to_dict('index')
print(OUT['oot']['crosstab_train6_full6'], OUT['oot']['ari_train6_vs_full6'], OUT['oot']['ari_train4_vs_full4'])
print(pd.DataFrame(OUT['oot']['by_segment']).T, flush=True)
# rank-based spearman between window non-comp ratio and FY14 non-comp ratio for retained (persistence)
r1 = pd.Series(seg_tab.loc[ret_mask, 'nc_win']).rank(); r2 = pd.Series(seg_tab.loc[ret_mask, 'nc14']).rank()
OUT['oot']['spearman_noncomp_persistence'] = float(np.corrcoef(r1, r2)[0, 1])

# ---------- (c) migration between W1 = FY12+FY13 and W2 = FY13+FY14 ----------
F1, X1, Xr1, mu1, sg1 = Ft, Xt, Xrt, mut, sgt
lo1 = np.percentile(F1[FEAT].values, 1, axis=0); hi1 = np.percentile(F1[FEAT].values, 99, axis=0)
C1 = np.array([X1[lt6 == l].mean(0) for l in range(6)])
F2, X2own, _, _, _ = window_features([2013, 2014]); F2 = F2.reset_index(drop=True)
X2 = (np.clip(F2[FEAT].values, lo1, hi1) - mu1) / sg1
l2 = np.argmin(((X2[:, None] - C1[None]) ** 2).sum(2), axis=1)
m1 = pd.Series(lt6, index=F1['Supplier Code']); m2 = pd.Series(l2, index=F2['Supplier Code'])
both = m1.index.intersection(m2.index)
trans = pd.crosstab(m1.loc[both].values, m2.loc[both].values)
OUT['migration'] = {'n_w1': int(len(m1)), 'n_w2': int(len(m2)), 'n_both': int(len(both)),
                    'stay_share': float((m1.loc[both].values == m2.loc[both].values).mean()),
                    'transition_counts': trans.to_dict('index'),
                    'exit_share_by_w1_segment': (1 - m1.index.isin(m2.index)).astype(float).__class__ and
                    pd.Series(~m1.index.isin(m2.index), index=m1.index).groupby(m1.values).mean().round(4).to_dict(),
                    'entrants_by_w2_segment': pd.Series(l2[~m2.index.isin(m1.index)]).value_counts().to_dict()}
print('migration', {k: v for k, v in OUT['migration'].items() if k != 'transition_counts'}); print(trans, flush=True)
# map W1 segments to full-period segments for naming
ctn = pd.crosstab(lt6[common], full_lab.reindex(Ft.loc[common, 'Supplier Code']).values)
OUT['w1_to_full_map'] = {int(r): int(ctn.loc[r].idxmax()) for r in ctn.index}

# ---------- (d) sensitivity ----------
sens = {}
ref6 = pd.Series(k6, index=F0['Supplier Code']); ref4 = pd.Series(km4, index=F0['Supplier Code'])
def compare(Fs, Xs, label):
    L6 = kmeans(Xs, 6, n_init=30); L4 = kmeans(Xs, 4, n_init=30)
    m = Fs['Supplier Code'].isin(ref6.index).values
    codes = Fs.loc[m, 'Supplier Code']
    r = {'n': int(len(Fs)), 'n_common': int(m.sum()),
         'ari6_common': ari(ref6.reindex(codes).values, L6[m]), 'ari4_common': ari(ref4.reindex(codes).values, L4[m]),
         'stab6': None}
    rng = np.random.RandomState(2024); aris = []
    for _ in range(20):
        idx = rng.choice(len(Xs), int(len(Xs) * 0.8), replace=False); Xsub = Xs[idx]
        sl = kmeans(Xsub, 6, n_init=10); Cs = np.array([Xsub[sl == l].mean(0) for l in np.unique(sl)])
        aris.append(ari(L6, np.argmin(((Xs[:, None] - Cs[None]) ** 2).sum(2), axis=1)))
    r['stab6'] = float(np.mean(aris))
    print(label, r, flush=True); return r
for (mi, ms) in [(5, 1000), (20, 10000), (10, 25000)]:
    Fs, Xs, *_ = build_features(raw, min_inv=mi, min_spend=ms); Fs = Fs.reset_index(drop=True)
    sens[f'threshold_{mi}_{ms}'] = compare(Fs, Xs, f'threshold {mi},{ms}')
# refined non-competitive definition: discretionary only (NCB, emergency, SCR, fair and reasonable)
DISC = {'ncb', 'emergency purchase', 'special category request (scr)', 'fair and reasonable'}
raw_d = raw.copy(); raw_d['is_noncompetitive'] = raw_d['Acquisition Method'].str.lower().isin(DISC).astype(int)
Fs, Xs, *_ = build_features(raw_d); Fs = Fs.reset_index(drop=True)
sens['discretionary_noncomp_definition'] = compare(Fs, Xs, 'discretionary definition')
raw_s = raw.copy(); set_competitive(raw_s, COMPETITIVE_METHODS - {'sb/dvbe option'})
Fs, Xs, *_ = build_features(raw_s); Fs = Fs.reset_index(drop=True)
sens['sbdvbe_as_noncompetitive'] = compare(Fs, Xs, 'SB/DVBE option non-competitive')
OUT['sensitivity'] = sens
json.dump(OUT, open('out_v05.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print('done', time.time() - t0)
