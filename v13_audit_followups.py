# Validation cells added after independent audit:
#  (a) record counts at each cleaning stage; (b) K=6 landscape on the same thresholds as K=4;
#  (c) out-of-time test against single-variable baselines matched to each outcome (circularity check);
#  (d) record-based route shares (K=6 segments and four-segment Core); card segment method mix;
#  (e) spend of the 431 moved suppliers; (f) data-quality audit of the largest suppliers;
#  (g) misc values cited in text.
import json, pickle, numpy as np, pandas as pd, sys
sys.path.insert(0, '.')
from pipeline import load_raw, build_features, kmeans, ari, clean_price, DATA_DIR
S = pickle.load(open('repro/state.pkl', 'rb')); X = S['X']; F0 = S['F'].reset_index(drop=True); km4 = S['km4']
k6 = np.load('out_k6.npy'); SEG4 = S['SEG_NAMES']
NAMES = {1: 'High-value service contractors', 5: 'Enterprise-wide vendors', 2: 'Scaling suppliers', 4: 'Routine multi-year suppliers', 0: 'Episodic suppliers', 3: 'Card-based micro-purchase suppliers'}
OUT = {}
# (a) cleaning stages (mirrors notebook cell 3 order)
from pipeline import _scprs_files
raw0 = pd.concat(_scprs_files(DATA_DIR, usecols=['Total Price', 'Supplier Code', 'Fiscal Year']), ignore_index=True)
OUT['columns'] = int(len(_scprs_files(DATA_DIR, nrows=1)[0].columns))
st = {'raw': len(raw0)}
raw0['price'] = raw0['Total Price'].apply(clean_price)
a = raw0.dropna(subset=['Supplier Code', 'price']); st['after_missing_supplier_or_price'] = len(a)
b = a[a['price'] > 0]; st['after_nonpositive'] = len(b); st['nonpositive_removed'] = len(a) - len(b)
st['missing_removed'] = len(raw0) - len(a)
c = b.dropna(subset=['Fiscal Year']); st['after_missing_fy'] = len(c)
OUT['cleaning_stages'] = st; print(st)
# (b) K=6 landscape with K=4 thresholds
k6ref, _, w6 = kmeans(X, 6, n_init=30, return_centers=True)
land = []
for seed in range(1, 31):
    L, C, W = kmeans(X, 6, n_init=30, seed=seed, return_centers=True); land.append((W, ari(k6, L)))
la = np.array(land)
OUT['k6_landscape'] = {'n': 30, 'n_ge_0.97': int((la[:, 1] >= 0.97).sum()), 'n_gt_0.99': int((la[:, 1] > 0.99).sum()),
                       'n_lt_0.80': int((la[:, 1] < 0.80).sum()), 'min_ari': float(la[:, 1].min()),
                       'max_rel_inertia_gap_lt_0.80': float(max([(w - w6) / w6 for w, r in land if r < 0.80], default=0))}
print(OUT['k6_landscape'])
# (c) out-of-time vs matched single-variable baselines
raw, _ = load_raw()
Ft, Xt, *_ = build_features(raw[raw['fy'].isin([2012, 2013])]); Ft = Ft.reset_index(drop=True)
lt6 = kmeans(Xt, 6, n_init=30); lt4 = kmeans(Xt, 4, n_init=30)
fy14 = raw[raw['fy'] == 2014]
o_sp = fy14.groupby('Supplier Code')['price'].sum(); o_cnt = fy14.groupby('Supplier Code')['price'].size(); o_nc = fy14.groupby('Supplier Code')['is_noncompetitive'].mean()
sc = Ft['Supplier Code']
y = {'retention': sc.map(o_sp).fillna(0).gt(0).astype(float).values, 'log_spend': np.log1p(sc.map(o_sp).fillna(0).values),
     'log_orders': np.log1p(sc.map(o_cnt).fillna(0).values), 'noncomp_retained': sc.map(o_nc).values}
rm = y['retention'] == 1
def sext(v): return pd.qcut(pd.Series(v).rank(method='first'), 6, labels=False).values
fy = raw[raw['fy'].isin([2012, 2013])].groupby(['Supplier Code', 'fy'])['price'].sum().unstack(fill_value=0)
pattern = fy.reindex(sc).apply(lambda r: ('12' if r[2012] > 0 else '') + ('13' if r[2013] > 0 else ''), axis=1).values
G = {'Spend sextiles': sext(Ft['total_spend'].values), 'Order-count sextiles': sext(Ft['invoice_count'].values),
     'Non-competitive-ratio sextiles': sext(Ft['non_competitive_ratio'].values), 'Activity pattern': pattern,
     'K-Means K=4 segments': lt4, 'K-Means K=6 segments': lt6}
G['Order-count sextiles x activity'] = np.array([f'{a}_{b}' for a, b in zip(G['Order-count sextiles'], pattern)])
G['Non-comp sextiles x activity'] = np.array([f'{a}_{b}' for a, b in zip(G['Non-competitive-ratio sextiles'], pattern)])
G['K=6 x non-comp sextiles'] = np.array([f'{a}_{b}' for a, b in zip(lt6, G['Non-competitive-ratio sextiles'])])
G['K=6 x order-count sextiles'] = np.array([f'{a}_{b}' for a, b in zip(lt6, G['Order-count sextiles'])])
def cv_pred(g, yy, folds=10, seed=2024):
    r = np.random.RandomState(seed); idx = r.permutation(len(yy)); fold = np.empty(len(yy), int); fold[idx] = np.arange(len(yy)) % folds
    g = pd.Series(g).astype(str).values; pred = np.empty(len(yy))
    for f in range(folds):
        tr = fold != f; te = ~tr; m = pd.Series(yy[tr]).groupby(g[tr]).mean(); pred[te] = pd.Series(g[te]).map(m).fillna(yy[tr].mean()).values
    return pred
def skill(yy, p): return 1 - ((yy - p) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
tab = {}; preds = {}
for gn, g in G.items():
    tab[gn] = {}
    for t in y:
        gg, yy = (g[rm], y[t][rm]) if t == 'noncomp_retained' else (g, y[t])
        p = cv_pred(gg, yy); preds[(gn, t)] = (yy, p); tab[gn][t] = float(skill(yy, p))
print(pd.DataFrame(tab).T.round(3))
OUT['oot_matched'] = tab
rng = np.random.RandomState(2024); bt = {}
for t, base in [('log_orders', 'Order-count sextiles'), ('log_orders', 'Order-count sextiles x activity'), ('noncomp_retained', 'Non-competitive-ratio sextiles'),
                ('noncomp_retained', 'Non-comp sextiles x activity')]:
    yy, p6 = preds[('K-Means K=6 segments', t)]; _, pb = preds[(base, t)]; d = []
    for _ in range(1000):
        i = rng.randint(0, len(yy), len(yy)); d.append(skill(yy[i], p6[i]) - skill(yy[i], pb[i]))
    bt[f'{t}: K6 - {base}'] = {'diff': float(skill(yy, p6) - skill(yy, pb)), 'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
for t, comb, base in [('noncomp_retained', 'K=6 x non-comp sextiles', 'Non-competitive-ratio sextiles'), ('log_orders', 'K=6 x order-count sextiles', 'Order-count sextiles')]:
    yy, pc = preds[(comb, t)]; _, pb = preds[(base, t)]; d = []
    for _ in range(1000):
        i = rng.randint(0, len(yy), len(yy)); d.append(skill(yy[i], pc[i]) - skill(yy[i], pb[i]))
    bt[f'{t}: {comb} - {base}'] = {'diff': float(skill(yy, pc) - skill(yy, pb)), 'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
for k, v in bt.items(): print(k, round(v['diff'], 3), np.round(v['ci95'], 3))
OUT['oot_matched_boot'] = bt
# window cluster composition (scaling)
full = pd.Series(k6, index=F0['Supplier Code']); cm = sc.isin(full.index).values
ct = pd.crosstab(lt6[cm], full.reindex(sc[cm]).values)
Ct = pd.DataFrame([Xt[lt6 == l].mean(0) for l in range(6)]); growth_cl = int(Ct[4].idxmax())
OUT['window_growth_cluster'] = {'n': int((lt6 == growth_cl).sum()), 'composition_full': {NAMES[int(k)]: int(v) for k, v in ct.loc[growth_cl].items() if v > 0}}
print(OUT['window_growth_cluster'])
# (d) record-based route shares
EX = {'services are specifically exempt by statute', 'services are specifically exempt by policy'}
DI = {'ncb', 'emergency purchase', 'special category request (scr)', 'fair and reasonable'}
LV = {'cmas', 'master service agreement', 'software license program', 'master purchase/price agreement', 'state price schedule'}
CO = {'informal competitive', 'formal competitive', 'wsca/coop', 'statewide contract', 'state programs', 'sb/dvbe option'}
def mc(m):
    m = str(m).lower(); return 'competitive' if m in CO else 'exempt' if m in EX else 'discretionary' if m in DI else 'LPA vehicle' if m in LV else 'other'
q = raw[raw['Supplier Code'].isin(F0['Supplier Code'])].copy(); q['mc'] = q['Acquisition Method'].map(mc)
q['seg6'] = q['Supplier Code'].map(dict(zip(F0['Supplier Code'], k6))); q['seg4'] = q['Supplier Code'].map(dict(zip(F0['Supplier Code'], [SEG4[l].split()[0] for l in km4])))
r6 = q.pivot_table(index='seg6', columns='mc', values='price', aggfunc='size', fill_value=0); r6 = r6.div(r6.sum(1), axis=0).rename(index=NAMES)
OUT['k6_record_share_by_route'] = r6.round(4).to_dict('index')
core = q[q.seg4 == 'Core']; rc = core['mc'].value_counts(normalize=True)
OUT['k4_core_record_share_by_route'] = rc.round(4).to_dict()
nc_core = core[core['mc'] != 'competitive']
OUT['k4_core_noncomp_records'] = {'exempt_share_of_noncomp_records': float((nc_core['mc'] == 'exempt').mean()), 'discretionary_share_of_noncomp_records': float((nc_core['mc'] == 'discretionary').mean())}
hv = q[q.seg6 == 1]; hvnc = hv[hv['mc'] != 'competitive']
OUT['hv_exempt_share_of_noncomp_spend'] = float(hvnc.loc[hvnc['mc'] == 'exempt', 'price'].sum() / hvnc['price'].sum())
OUT['hv_noncomp_records'] = {'exempt_share': float((hvnc['mc'] == 'exempt').mean()), 'discretionary_share': float((hvnc['mc'] == 'discretionary').mean())}
card = q[(q.seg6 == 3) & (q['mc'] == 'discretionary')]
OUT['card_discretionary_spend_by_method'] = (card.groupby('Acquisition Method')['price'].sum() / card['price'].sum()).round(4).to_dict()
print(r6.round(3)); print(OUT['k4_core_record_share_by_route'], OUT['k4_core_noncomp_records'], OUT['hv_exempt_share_of_noncomp_spend'], OUT['hv_noncomp_records'], OUT['card_discretionary_spend_by_method'])
# (e) moved suppliers
alt = kmeans(X, 4, n_init=30, seed=5)
corelab = [l for l in SEG4 if SEG4[l].startswith('Core')][0]
moved = (km4 == corelab) & (alt == 0); stay = (km4 == corelab) & ~moved
OUT['moved_431'] = {'n': int(moved.sum()), 'median_spend_moved': float(F0.loc[moved, 'total_spend'].median()), 'median_spend_rest_core': float(F0.loc[stay, 'total_spend'].median())}
print(OUT['moved_431'])
# (f) data-quality audit of largest suppliers
qq = raw.groupby('Supplier Code').agg(spend=('price', 'sum'), n=('price', 'size'), max_rec=('price', 'max'))
top = qq.sort_values('spend', ascending=False).head(32)
top['max_share'] = top['max_rec'] / top['spend']
OUT['top32_audit'] = {'n_single_record_over_1B': int((raw['price'] > 1e9).sum()), 'max_record_B': float(raw['price'].max() / 1e9),
                      'top10_median_records': float(top.head(10)['n'].median()), 'top32_median_max_share': float(top['max_share'].median()),
                      'top32_n_with_max_share_gt_0.9': int((top['max_share'] > 0.9).sum())}
big = raw.sort_values('price', ascending=False).head(10)[['Supplier Code', 'price', 'Acquisition Method', 'Department Name', 'Segment Title', 'fy']]
big['price'] = (big['price'] / 1e9).round(3)
print(OUT['top32_audit']); print(big.to_string())
OUT['largest_records'] = big.astype(str).to_dict('records')
# (g) misc
OUT['k4_core_median_noncomp'] = float(S['PROF'][corelab]['median_non_competitive_ratio'])
OUT['k4_window_ari'] = json.load(open('out_v05.json'))['oot']['ari_train4_vs_full4']
json.dump(OUT, open('out_v13.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
