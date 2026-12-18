# Validation/extension cells that need transaction-level data:
#  (a) data inventory and coverage of qualified suppliers
#  (b) decomposition of the non-competitive construct by acquisition-method class
#  (c) hold-out variables NOT used in clustering, by segment (external validity), with tests
#  (d) comparison with ABC (Pareto) spend classification
#  (e) tie-corrected Kruskal-Wallis with Bonferroni p; Cohen's d for every CalCard pair
#  (f) concentration within segments
import pickle, json, numpy as np, pandas as pd, sys, itertools
sys.path.insert(0, '.')
from pipeline import load_raw, kruskal_tie_corrected, chi2_sf, ari, FEAT
S = pickle.load(open('repro/state.pkl', 'rb'))
F = S['F'].reset_index(drop=True); X = S['X']; km4 = S['km4']; SEG = S['SEG_NAMES']
seg = np.array([SEG[l].split()[0] for l in km4]); F['segment'] = seg
ORDER = ['Strategic', 'Core', 'Preferred', 'Transactional']
OUT = {}
raw, n_raw = load_raw()
OUT['inventory'] = {'raw_rows': n_raw, 'clean_rows': len(raw), 'suppliers_all': int(raw['Supplier Code'].nunique()),
                    'spend_all_B': raw['price'].sum() / 1e9, 'segment_codes': int(raw['Segment'].nunique()),
                    'po_numbers': int(raw['Purchase Order Number'].nunique()) if 'Purchase Order Number' in raw else None}
q = raw[raw['Supplier Code'].isin(F['Supplier Code'])].copy()
q['segment'] = q['Supplier Code'].map(dict(zip(F['Supplier Code'], F['segment'])))
OUT['inventory'].update({'qualified_records': len(q), 'qualified_spend_B': q['price'].sum() / 1e9,
                         'qualified_share_spend': q['price'].sum() / raw['price'].sum(),
                         'qualified_share_suppliers': len(F) / raw['Supplier Code'].nunique(),
                         'qualified_share_records': len(q) / len(raw)})
print(OUT['inventory'])

# ---------- (b) acquisition-method classes ----------
EXEMPT = {'services are specifically exempt by statute', 'services are specifically exempt by policy'}
DISCRETIONARY = {'ncb', 'emergency purchase', 'special category request (scr)', 'fair and reasonable'}
LPA_VEHICLE = {'cmas', 'master service agreement', 'software license program', 'master purchase/price agreement',
               'state price schedule'}
COMPET = {'informal competitive', 'formal competitive', 'wsca/coop', 'statewide contract', 'state programs', 'sb/dvbe option'}
def mclass(m):
    m = str(m).lower()
    if m in COMPET: return 'competitive (code)'
    if m in EXEMPT: return 'exempt (statute/policy)'
    if m in DISCRETIONARY: return 'discretionary non-competitive'
    if m in LPA_VEHICLE: return 'LPA vehicle'
    return 'other non-competitive'
raw['mclass'] = raw['Acquisition Method'].map(mclass); q['mclass'] = q['Acquisition Method'].map(mclass)
OUT['method_table'] = (raw.groupby(['Acquisition Method', 'mclass']).agg(records=('price', 'size'), spend_B=('price', 'sum'))
                       .assign(spend_B=lambda d: d.spend_B / 1e9).reset_index().sort_values('spend_B', ascending=False)
                       .to_dict('records'))
cls = q.pivot_table(index='segment', columns='mclass', values='price', aggfunc='sum', fill_value=0)
OUT['spend_share_by_class'] = (cls.div(cls.sum(1), axis=0)).loc[ORDER].round(4).to_dict('index')
OUT['spend_B_by_class'] = (cls / 1e9).loc[ORDER].round(3).to_dict('index')
rec = q.pivot_table(index='segment', columns='mclass', values='price', aggfunc='size', fill_value=0)
OUT['record_share_by_class'] = (rec.div(rec.sum(1), axis=0)).loc[ORDER].round(4).to_dict('index')
# supplier-level ratios by class (median)
sup = q.groupby(['Supplier Code', 'mclass']).size().unstack(fill_value=0)
sup = sup.div(sup.sum(1), axis=0)
sup['segment'] = sup.index.map(dict(zip(F['Supplier Code'], F['segment'])))
OUT['median_record_ratio_by_class'] = sup.groupby('segment').median().loc[ORDER].round(3).to_dict('index')
OUT['mean_record_ratio_by_class'] = sup.groupby('segment').mean().loc[ORDER].round(3).to_dict('index')
print(pd.DataFrame(OUT['spend_share_by_class']).T)
print(pd.DataFrame(OUT['median_record_ratio_by_class']).T)

# ---------- (c) hold-out variables ----------
def tok(s): return set(str(s).replace(',', ' ').split()) if pd.notna(s) else set()
qual = q.groupby('Supplier Code')['Supplier Qualifications'].agg(lambda s: set().union(*[tok(v) for v in s]))
def has(sset, keys): return any(any(k in t for k in keys) for t in sset)
H = pd.DataFrame(index=F['Supplier Code'])
H['sb_certified'] = qual.reindex(H.index).map(lambda s: has(s, ['SB']) and True).astype(float)
H['dvbe_certified'] = qual.reindex(H.index).map(lambda s: has(s, ['DVBE'])).astype(float)
zipc = q.groupby('Supplier Code')['Supplier Zip Code'].agg(lambda s: s.dropna().astype(str).str[:5].mode().iloc[0] if s.notna().any() else np.nan)
def in_ca(z):
    try: z = int(str(z)[:5]); return float(90001 <= z <= 96162)
    except: return np.nan
H['in_state'] = zipc.reindex(H.index).map(in_ca)
at = q.groupby('Supplier Code').apply(lambda d: pd.Series({
    'services_spend_share': d.loc[d['Acquisition Type'].str.contains('Services', na=False), 'price'].sum() / d['price'].sum(),
    'it_spend_share': d.loc[d['Acquisition Type'].str.startswith('IT', na=False), 'price'].sum() / d['price'].sum()}))
H = H.join(at)
pdte = pd.to_datetime(q['Purchase Date'], errors='coerce')
q['june'] = (pdte.dt.month == 6).astype(float)
H['june_record_share'] = q.groupby('Supplier Code')['june'].mean().reindex(H.index)
H['exempt_record_share'] = q.assign(e=(q['mclass'] == 'exempt (statute/policy)').astype(float)).groupby('Supplier Code')['e'].mean().reindex(H.index)
H['discretionary_record_share'] = q.assign(e=(q['mclass'] == 'discretionary non-competitive').astype(float)).groupby('Supplier Code')['e'].mean().reindex(H.index)
H['segment'] = F.set_index('Supplier Code')['segment']
OUT['holdout_missing'] = H.isna().sum().to_dict()
hold = {}
for col in ['sb_certified', 'dvbe_certified', 'in_state']:
    t = pd.crosstab(H['segment'], H[col])
    obs = t.values; exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    x2 = ((obs - exp) ** 2 / exp).sum(); dof = (obs.shape[0] - 1) * (obs.shape[1] - 1)
    p, lp = chi2_sf(x2, dof)
    cv = np.sqrt(x2 / (obs.sum() * (min(obs.shape) - 1)))
    hold[col] = {'share': H.groupby('segment')[col].mean().loc[ORDER].round(3).to_dict(),
                 'chi2': float(x2), 'dof': dof, 'log10p': lp, 'cramers_v': float(cv)}
for col in ['services_spend_share', 'it_spend_share', 'june_record_share', 'exempt_record_share', 'discretionary_record_share']:
    groups = [H.loc[H['segment'] == s, col].dropna().values for s in ORDER]
    Hc, p, lp = kruskal_tie_corrected(groups)
    n = sum(len(g) for g in groups)
    eps2 = (Hc - 4 + 1) / (n - 4)   # eta-squared based on H (Tomczak & Tomczak form)
    hold[col] = {'median': {s: float(np.median(g)) for s, g in zip(ORDER, groups)},
                 'mean': {s: float(np.mean(g)) for s, g in zip(ORDER, groups)},
                 'H': float(Hc), 'log10p': lp, 'eta2_H': float(eps2)}
OUT['holdout'] = hold
for k, v in hold.items(): print(k, v)
# dominant UNSPSC segment titles by spend per segment
dom = q.groupby(['segment', 'Segment Title'])['price'].sum().reset_index()
OUT['top_categories'] = {s: (dom[dom.segment == s].sort_values('price', ascending=False).head(4)
                             .assign(share=lambda d: d.price / q.loc[q.segment == s, 'price'].sum())
                             [['Segment Title', 'share']].round(3).values.tolist()) for s in ORDER}
print(OUT['top_categories'])

# ---------- (d) ABC classification ----------
Fs = F.sort_values('total_spend', ascending=False).copy()
cum = Fs['total_spend'].cumsum() / Fs['total_spend'].sum()
Fs['abc'] = np.where(cum.shift(fill_value=0) < 0.80, 'A', np.where(cum.shift(fill_value=0) < 0.95, 'B', 'C'))
F = F.merge(Fs[['Supplier Code', 'abc']], on='Supplier Code')
ct = pd.crosstab(F['segment'], F['abc']).loc[ORDER]
OUT['abc_crosstab'] = ct.to_dict('index')
OUT['abc_sizes'] = F['abc'].value_counts().to_dict()
OUT['ari_segments_vs_abc'] = ari(pd.factorize(F['segment'])[0], pd.factorize(F['abc'])[0])
# within ABC class A: differences across segments on managerial levers
A = F[F.abc == 'A']
OUT['class_A_profiles'] = A.groupby('segment')[['total_spend', 'invoice_count', 'department_breadth', 'non_competitive_ratio', 'lpa_ratio', 'active_fy_count']].median().round(3).to_dict('index')
HA = H.loc[A['Supplier Code']]
OUT['class_A_holdout'] = HA.groupby('segment')[['exempt_record_share', 'discretionary_record_share', 'services_spend_share', 'sb_certified']].mean().round(3).to_dict('index')
print(ct); print('ARI seg vs ABC', OUT['ari_segments_vs_abc']); print(OUT['class_A_profiles']); print(OUT['class_A_holdout'])
F[['Supplier Code', 'segment', 'abc']].to_csv('out_segments_abc.csv', index=False)
H.to_csv('out_holdout_supplier.csv')

# ---------- (e) Kruskal-Wallis tie-corrected and Cohen's d ----------
kw = []
for fi, f in enumerate(FEAT):
    groups = [X[km4 == l, fi] for l in np.unique(km4)]
    Hc, p, lp = kruskal_tie_corrected(groups)
    lpb = min(0.0, lp + np.log10(12))
    kw.append({'feature': f, 'H_notebook': S['STAT'][f]['H'], 'H_tie_corrected': Hc, 'log10_p': lp,
               'log10_p_bonferroni': lpb, 'passes_0.001': lpb < -3})
OUT['kruskal'] = kw
for r in kw: print(r)
def cohen_d(a, b):
    ps = np.sqrt(((len(a) - 1) * a.std() ** 2 + (len(b) - 1) * b.std() ** 2) / (len(a) + len(b) - 2))
    return abs(a.mean() - b.mean()) / ps if ps > 0 else 0.0
ci = FEAT.index('calcard_ratio')
OUT['calcard_d_pairs'] = {f'{SEG[a].split()[0]}-{SEG[b].split()[0]}': cohen_d(X[km4 == a, ci], X[km4 == b, ci])
                          for a, b in itertools.combinations(np.unique(km4), 2)}
print(OUT['calcard_d_pairs'])

# ---------- (f) concentration ----------
conc = {}
for s in ORDER:
    v = np.sort(F.loc[F.segment == s, 'total_spend'].values)[::-1]
    sh = v / v.sum()
    conc[s] = {'top10_share': float(sh[:10].sum()), 'top1pct_share': float(sh[:max(1, int(len(v) * 0.01))].sum()),
               'hhi': float((sh ** 2).sum() * 10000), 'spend_B': float(v.sum() / 1e9)}
v = np.sort(F['total_spend'].values)[::-1]; sh = v / v.sum()
conc['all'] = {'top10_share': float(sh[:10].sum()), 'top1pct_share': float(sh[:int(len(v) * 0.01)].sum()), 'top20pct_share': float(sh[:int(len(v) * 0.2)].sum())}
OUT['concentration'] = conc
print(conc)
# Core spend by method class in dollars
OUT['core_noncomp_spend_B'] = float(q.loc[(q.segment == 'Core') & (q.is_noncompetitive == 1), 'price'].sum() / 1e9)
OUT['core_exempt_spend_B'] = float(q.loc[(q.segment == 'Core') & (q.mclass == 'exempt (statute/policy)'), 'price'].sum() / 1e9)
OUT['core_discretionary_spend_B'] = float(q.loc[(q.segment == 'Core') & (q.mclass == 'discretionary non-competitive'), 'price'].sum() / 1e9)
OUT['records_per_po'] = float(len(raw) / raw['Purchase Order Number'].nunique()) if 'Purchase Order Number' in raw else None
print({k: OUT[k] for k in ['core_noncomp_spend_B', 'core_exempt_spend_B', 'core_discretionary_spend_B']})
json.dump(OUT, open('out_v03.json', 'w'), indent=1, default=float)
