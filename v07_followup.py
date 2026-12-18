# Validation/extension cells (follow-up):
#  (a) out-of-time validity vs stronger simple baselines (activity pattern; sextiles x activity),
#      with paired bootstrap 95% intervals for the K=6 advantage
#  (b) feature reduction tested at K=6 (PCA-7; VIF-reduced)
#  (c) K=6 segment table with names, ABC cross-tab, activity distribution, top-supplier shares,
#      method-class decomposition, hold-out tests, KW per feature (tie-corrected) at K=6
import pickle, json, numpy as np, pandas as pd, sys, itertools
sys.path.insert(0, '.')
from pipeline import (load_raw, build_features, kmeans, ari, silhouette, dist_matrix, FEAT,
                      kruskal_tie_corrected, chi2_sf)
S = pickle.load(open('repro/state.pkl', 'rb'))
X = S['X']; F0 = S['F'].reset_index(drop=True); N = len(X)
k6 = np.load('out_k6.npy'); agree6 = np.load('out_agree6.npy')
NAMES = {1: 'High-value service contractors', 5: 'Enterprise-wide vendors', 2: 'Scaling suppliers',
         4: 'Routine multi-year suppliers', 0: 'Episodic suppliers', 3: 'Card-based micro-purchase suppliers'}
ORDER = [1, 5, 2, 4, 0, 3]
OUT = {'names': NAMES, 'order': ORDER}
raw, _ = load_raw()

# ---------- (a) out-of-time with stronger baselines ----------
Ft, Xt, *_ = build_features(raw[raw['fy'].isin([2012, 2013])]); Ft = Ft.reset_index(drop=True)
lt6 = kmeans(Xt, 6, n_init=30); lt4 = kmeans(Xt, 4, n_init=30)
assert ari(lt6, kmeans(Xt, 6, n_init=30)) == 1.0
fy = raw[raw['fy'].isin([2012, 2013])].groupby(['Supplier Code', 'fy'])['price'].sum().unstack(fill_value=0)
pattern = fy.reindex(Ft['Supplier Code']).apply(lambda r: ('12' if r[2012] > 0 else '') + ('13' if r[2013] > 0 else ''), axis=1).values
fy14 = raw[raw['fy'] == 2014]
o_sp = fy14.groupby('Supplier Code')['price'].sum(); o_cnt = fy14.groupby('Supplier Code')['price'].size()
o_nc = fy14.groupby('Supplier Code')['is_noncompetitive'].mean()
sc = Ft['Supplier Code']
y_ret = sc.map(o_sp).fillna(0).gt(0).astype(float).values
y_lsp = np.log1p(sc.map(o_sp).fillna(0).values); y_lcnt = np.log1p(sc.map(o_cnt).fillna(0).values)
y_nc = sc.map(o_nc).values; rm = y_ret == 1
sp = Ft['total_spend'].values
sext = pd.qcut(pd.Series(sp).rank(method='first'), 6, labels=False).values
o = np.argsort(-sp); cum = np.cumsum(sp[o]) / sp.sum(); prev = np.r_[0, cum[:-1]]
abc = np.empty(len(sp), object); abc[o] = np.where(prev < 0.8, 'A', np.where(prev < 0.95, 'B', 'C'))
G = {'ABC classes (3)': abc, 'Spend sextiles (6)': sext, 'Activity pattern (3)': pattern,
     'Spend sextiles x activity (18)': np.array([f'{a}_{b}' for a, b in zip(sext, pattern)]),
     'K-Means K=4 segments': lt4, 'K-Means K=6 segments': lt6,
     'Spend sextiles x K=6 (36)': np.array([f'{a}_{b}' for a, b in zip(sext, lt6)])}
def cv_pred(g, y, folds=10, seed=2024):
    rng = np.random.RandomState(seed); idx = rng.permutation(len(y)); fold = np.empty(len(y), int)
    fold[idx] = np.arange(len(y)) % folds; g = pd.Series(g).astype(str).values; pred = np.empty(len(y))
    for f in range(folds):
        tr = fold != f; te = ~tr
        m = pd.Series(y[tr]).groupby(g[tr]).mean(); pred[te] = pd.Series(g[te]).map(m).fillna(y[tr].mean()).values
    return pred
def skill(y, p):  # 1 - SSE/SST  (Brier skill for binary y, R2 for continuous y)
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
targets = {'retention': (y_ret, None), 'log_spend': (y_lsp, None), 'log_orders': (y_lcnt, None), 'noncomp_retained': (y_nc, rm)}
preds = {t: {} for t in targets}; table = {}
for gname, g in G.items():
    table[gname] = {}
    for t, (y, m) in targets.items():
        gg, yy = (g, y) if m is None else (g[m], y[m])
        p = cv_pred(gg, yy); preds[t][gname] = (yy, p)
        reps = [skill(yy, cv_pred(gg, yy, seed=s)) for s in range(10)]
        table[gname][t] = {'skill': float(skill(yy, p)), 'rep_sd': float(np.std(reps))}
print(pd.DataFrame({g: {t: round(v['skill'], 3) for t, v in d.items()} for g, d in table.items()}).T)
# paired bootstrap: K=6 vs best simple baseline (sextiles x activity) and vs spend sextiles
boot = {}
rng = np.random.RandomState(2024)
for t in targets:
    yy, p6 = preds[t]['K-Means K=6 segments']
    for base in ['Spend sextiles (6)', 'Spend sextiles x activity (18)']:
        _, pb = preds[t][base]; diffs = []
        for _ in range(1000):
            i = rng.randint(0, len(yy), len(yy))
            diffs.append(skill(yy[i], p6[i]) - skill(yy[i], pb[i]))
        boot[f'{t}: K6 - {base}'] = {'diff': float(skill(yy, p6) - skill(yy, pb)), 'ci95': [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    yy, pc = preds[t]['Spend sextiles x K=6 (36)']; _, ps = preds[t]['Spend sextiles (6)']; diffs = []
    for _ in range(1000):
        i = rng.randint(0, len(yy), len(yy)); diffs.append(skill(yy[i], pc[i]) - skill(yy[i], ps[i]))
    boot[f'{t}: sextiles x K6 - sextiles'] = {'diff': float(skill(yy, pc) - skill(yy, ps)), 'ci95': [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
for k, v in boot.items(): print(k, {a: np.round(b, 3) for a, b in v.items()})
OUT['oot_table'] = table; OUT['oot_boot'] = boot
OUT['oot_n'] = int(len(Ft)); OUT['oot_retention_rate'] = float(y_ret.mean()); OUT['oot_n_retained'] = int(rm.sum())
# name window segments by majority mapping to full-period segments
full = pd.Series(k6, index=F0['Supplier Code'])
cm = Ft['Supplier Code'].isin(full.index).values
ctab = pd.crosstab(lt6[cm], full.reindex(Ft.loc[cm, 'Supplier Code']).values)
wmap = {int(r): int(ctab.loc[r].idxmax()) for r in ctab.index}
OUT['window_map'] = wmap; OUT['window_crosstab'] = ctab.to_dict('index')
OUT['window_ari_vs_full'] = ari(lt6[cm], full.reindex(Ft.loc[cm, 'Supplier Code']).values)
bt = pd.DataFrame({'seg': [NAMES[wmap[l]] for l in lt6], 'ret': y_ret, 'sp14': sc.map(o_sp).fillna(0).values,
                   'nc14': y_nc, 'ncw': Ft['non_competitive_ratio'].values, 'n_ord14': sc.map(o_cnt).fillna(0).values})
OUT['oot_by_segment'] = bt.groupby('seg').apply(lambda d: pd.Series({
    'n': len(d), 'retention': d.ret.mean(), 'median_fy14_spend_retained': d.loc[d.ret == 1, 'sp14'].median(),
    'median_fy14_orders_retained': d.loc[d.ret == 1, 'n_ord14'].median(),
    'median_nc_window': d.ncw.median(), 'median_nc_fy14': d.loc[d.ret == 1, 'nc14'].median()})).round(4).to_dict('index')
print(pd.DataFrame(OUT['oot_by_segment']).T)

# ---------- (b) feature reduction at K=6 ----------
def perm_null(Xm, k, B=20, seed=7):
    r = np.random.RandomState(seed); v = []
    for _ in range(B):
        Xp = np.column_stack([r.permutation(Xm[:, j]) for j in range(Xm.shape[1])])
        v.append(silhouette(kmeans(Xp, k, n_init=10), dist_matrix(Xp)))
    return float(np.mean(v)), float(np.std(v))
def stab(Xm, k, L, it=30):
    r = np.random.RandomState(2024); a = []
    for _ in range(it):
        idx = r.choice(len(Xm), int(len(Xm) * 0.8), replace=False); Xs = Xm[idx]; sl = kmeans(Xs, k, n_init=10)
        Cs = np.array([Xs[sl == l].mean(0) for l in np.unique(sl)]); a.append(ari(L, np.argmin(((Xm[:, None] - Cs[None]) ** 2).sum(2), axis=1)))
    return float(np.mean(a)), float(np.std(a))
ev, evec = np.linalg.eigh(np.cov(X.T)); evec = evec[:, ::-1]
fr = {}
for name, Xm in {'All 12 features': X, 'PCA, 7 components': X @ evec[:, :7],
                 'VIF-reduced (11 features)': np.delete(X, FEAT.index('total_spend_log'), axis=1)}.items():
    L = kmeans(Xm, 6, n_init=30); s = silhouette(L, dist_matrix(Xm)); nm, nsd = perm_null(Xm, 6); st, ssd = stab(Xm, 6, L)
    fr[name] = {'dims': int(Xm.shape[1]), 'sil': s, 'null': nm, 'null_sd': nsd, 'excess': s - nm, 'z': (s - nm) / nsd,
                'stab': st, 'stab_sd': ssd, 'ari_vs_k6': ari(k6, L), 'min_size': int(np.bincount(L).min())}
    print(name, {a: round(b, 3) for a, b in fr[name].items()})
OUT['feature_reduction_k6'] = fr

# ---------- (c) K=6 segment description ----------
F = F0.copy(); F['seg'] = k6; F['agree'] = agree6
tot = F['total_spend'].sum()
rows = {}
for l in ORDER:
    d = F[F.seg == l]; v = np.sort(d['total_spend'].values)[::-1]
    rows[NAMES[l]] = {'n': len(d), 'pct_sup': 100 * len(d) / N, 'pct_spend': 100 * v.sum() / tot, 'spend_B': v.sum() / 1e9,
                      'median_spend': float(np.median(v)), 'median_orders': float(d['invoice_count'].median()),
                      'median_order_value': float(d['median_invoice_value'].median()),
                      'median_active_fy': float(d['active_fy_count'].median()), 'share_active_1fy': float((d['active_fy_count'] == 1).mean()),
                      'share_active_3fy': float((d['active_fy_count'] == 3).mean()),
                      'median_growth': float(d['spend_growth'].median()), 'median_depts': float(d['department_breadth'].median()),
                      'median_categories': float(d['category_breadth'].median()), 'mean_lpa': float(d['lpa_ratio'].mean()),
                      'median_calcard': float(d['calcard_ratio'].median()), 'mean_calcard': float(d['calcard_ratio'].mean()),
                      'median_noncomp': float(d['non_competitive_ratio'].median()),
                      'top10_share_of_segment_spend': float(v[:10].sum() / v.sum()),
                      'mean_agree': float(d['agree'].mean()), 'share_agree_ge_0.9': float((d['agree'] >= 0.9).mean())}
OUT['k6_table'] = rows
print(pd.DataFrame(rows).round(3))
abcF = pd.read_csv('out_segments_abc.csv').set_index('Supplier Code')['abc']
F['abc'] = F['Supplier Code'].map(abcF)
OUT['k6_abc'] = pd.crosstab(F['seg'].map(NAMES), F['abc']).to_dict('index')
OUT['ari_k6_vs_abc'] = ari(k6, pd.factorize(F['abc'])[0])
print(pd.crosstab(F['seg'].map(NAMES), F['abc']), OUT['ari_k6_vs_abc'])
# method-class decomposition by K=6 segment
EX = {'services are specifically exempt by statute', 'services are specifically exempt by policy'}
DI = {'ncb', 'emergency purchase', 'special category request (scr)', 'fair and reasonable'}
LV = {'cmas', 'master service agreement', 'software license program', 'master purchase/price agreement', 'state price schedule'}
CO = {'informal competitive', 'formal competitive', 'wsca/coop', 'statewide contract', 'state programs', 'sb/dvbe option'}
def mc(m):
    m = str(m).lower()
    return 'competitive' if m in CO else 'exempt' if m in EX else 'discretionary' if m in DI else 'LPA vehicle' if m in LV else 'other'
q = raw[raw['Supplier Code'].isin(F['Supplier Code'])].copy()
q['seg'] = q['Supplier Code'].map(dict(zip(F['Supplier Code'], F['seg']))); q['mc'] = q['Acquisition Method'].map(mc)
pv = q.pivot_table(index='seg', columns='mc', values='price', aggfunc='sum', fill_value=0)
OUT['k6_spend_share_by_method'] = pv.div(pv.sum(1), axis=0).rename(index=NAMES).round(4).to_dict('index')
OUT['k6_spend_B_by_method'] = (pv / 1e9).rename(index=NAMES).round(3).to_dict('index')
print(pd.DataFrame(OUT['k6_spend_share_by_method']).T)
# hold-out tests at K=6
H = pd.read_csv('out_holdout_supplier.csv').set_index('Supplier Code').drop(columns=['segment'])
H = H.join(F.set_index('Supplier Code')['seg'])
ho = {}
for col in ['sb_certified', 'dvbe_certified', 'in_state']:
    t = pd.crosstab(H['seg'], H[col]); ob = t.values; ex = ob.sum(1, keepdims=True) * ob.sum(0, keepdims=True) / ob.sum()
    x2 = ((ob - ex) ** 2 / ex).sum(); dof = (ob.shape[0] - 1) * (ob.shape[1] - 1); p, lp = chi2_sf(x2, dof)
    ho[col] = {'share': H.groupby('seg')[col].mean().rename(index=NAMES).round(3).to_dict(), 'chi2': float(x2), 'dof': dof,
               'log10p': lp, 'cramers_v': float(np.sqrt(x2 / (ob.sum() * (min(ob.shape) - 1))))}
for col in ['services_spend_share', 'it_spend_share', 'june_record_share']:
    gr = [H.loc[H.seg == l, col].dropna().values for l in ORDER]; Hc, p, lp = kruskal_tie_corrected(gr); n = sum(map(len, gr))
    ho[col] = {'mean': {NAMES[l]: float(np.mean(g)) for l, g in zip(ORDER, gr)}, 'median': {NAMES[l]: float(np.median(g)) for l, g in zip(ORDER, gr)},
               'H': float(Hc), 'log10p': lp, 'epsilon2': float(Hc / ((n ** 2 - 1) / (n + 1)))}
OUT['k6_holdout'] = ho
for k, v in ho.items(): print(k, v)
dom = q.groupby(['seg', 'Segment Title'])['price'].sum().reset_index()
OUT['k6_top_categories'] = {NAMES[l]: dom[dom.seg == l].sort_values('price', ascending=False).head(3)
                            .assign(sh=lambda d: d.price / q.loc[q.seg == l, 'price'].sum())[['Segment Title', 'sh']].round(3).values.tolist() for l in ORDER}
print(OUT['k6_top_categories'])
kw = []
for fi, f in enumerate(FEAT):
    gr = [X[k6 == l, fi] for l in range(6)]; Hc, p, lp = kruskal_tie_corrected(gr)
    kw.append({'feature': f, 'H': float(Hc), 'log10p_bonf': float(min(0, lp + np.log10(12))), 'epsilon2': float(Hc / ((N ** 2 - 1) / (N + 1)))})
OUT['k6_kw'] = kw
print(pd.DataFrame(kw).round(3))
F[['Supplier Code', 'seg', 'agree', 'abc']].assign(segment=F['seg'].map(NAMES)).to_csv('out_k6_assignments.csv', index=False)
json.dump(OUT, open('out_v07.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
