# Formats every manuscript table cell from paper_values_v2.json and analysis outputs (no hand-typed numbers).
import json, numpy as np, pandas as pd
V = json.load(open('paper_values_v2.json'))
n11 = json.load(open('out_v11.json'))
import pickle
S = pickle.load(open('repro/state.pkl', 'rb'))
V['noise_k6'] = n11
json.dump(V, open('paper_values_v2.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
N = 3246
SEGS = ['High-value service contractors', 'Enterprise-wide vendors', 'Scaling suppliers',
        'Routine multi-year suppliers', 'Episodic suppliers', 'Card-based micro-purchase suppliers']
def f(x, d=3): return f'{x:.{d}f}'.replace('-', '−')
def c(x): return f'{x:,.0f}'
T = {}
# Table 2: K selection
rows = []
for r in V['k_selection']:
    rows.append([str(r['K']), f(r['silhouette']), f"{f(r['null_mean'])} ({f(r['null_sd'])})", f(r['z'], 2), f(r['dbi'], 2), f(r['chi'], 1),
                 f"{f(r['stab'])} ({f(r['stab_sd'])})", f"{c(r['min_size'])} ({f(r['min_pct'], 1)})", 'Yes' if r['passes'] else 'No'])
T['t2'] = rows
# Table 3: algorithms
alg = {a['algorithm']: a for a in V['algorithms']}
order = [('K-Means K=2', 'K-Means, K = 2'), ('K-Means K=4', 'K-Means, K = 4'), ('GMM K=4', 'GMM, K = 4'), ('Agglomerative Ward K=4', 'Ward, K = 4'),
         ('Spectral K=4', 'Spectral, K = 4'), ('K-Means K=6', 'K-Means, K = 6'), ('GMM K=6', 'GMM, K = 6'), ('Agglomerative Ward K=6', 'Ward, K = 6'),
         ('Spectral K=6', 'Spectral, K = 6'), ('DBSCAN', 'DBSCAN'), ('OPTICS', 'OPTICS')]
rows = []
for k, lab in order:
    a = alg[k]
    st = 'n/a' if a['stab'] in (None, 'None') or (isinstance(a['stab'], float) and np.isnan(a['stab'])) else f"{f(a['stab'])} ({f(a['stab_sd'])})"
    rows.append([lab, str(a['clusters']), f"{c(a['unassigned'])} ({f(a['unassigned_pct'], 1)})", f(a['sil']), f(a['dbi'], 2), f(a['chi'], 1), st])
T['t3'] = rows
# Table 4: segment profiles
k6 = V['k6_table']; jac = V['k6_jaccard']
def seg_row(label, fn): return [label] + [fn(s) for s in SEGS]
T['t4'] = [
    seg_row('Suppliers, n (%)', lambda s: f"{c(k6[s]['n'])} ({f(k6[s]['pct_sup'], 1)})"),
    seg_row('Spend, $ billion (% of total)', lambda s: (f"{f(k6[s]['spend_B'], 1)} ({f(k6[s]['pct_spend'], 1)})" if k6[s]['spend_B'] >= 1 else
                                                       f"{f(k6[s]['spend_B'], 2)} ({f(k6[s]['pct_spend'], 1) if k6[s]['pct_spend'] >= 0.1 else '<0.1'})")),
    seg_row('Median total spend, $', lambda s: c(k6[s]['median_spend'])),
    seg_row('Median orders', lambda s: f"{k6[s]['median_orders']:g}"),
    seg_row('Median order value, $', lambda s: c(k6[s]['median_order_value'])),
    seg_row('Active in all three years, %', lambda s: f(100 * k6[s]['share_active_3fy'], 1)),
    seg_row('Active in one year only, %', lambda s: f(100 * k6[s]['share_active_1fy'], 1)),
    seg_row('Median spend growth', lambda s: f(k6[s]['median_growth'], 2)),
    seg_row('Median departments served', lambda s: f"{k6[s]['median_depts']:g}"),
    seg_row('Median UNSPSC segments', lambda s: f"{k6[s]['median_categories']:g}"),
    seg_row('Mean LPA ratio', lambda s: f(k6[s]['mean_lpa'], 2)),
    seg_row('Median CalCard ratio', lambda s: f(k6[s]['median_calcard'], 2)),
    seg_row('Median non-competitive ratio', lambda s: f(k6[s]['median_noncomp'], 2)),
    seg_row('Top-10 suppliers’ share of segment spend, %', lambda s: f(100 * k6[s]['top10_share_of_segment_spend'], 1)),
    seg_row('Cluster-wise Jaccard, mean', lambda s: f(jac[s]['mean'], 2)),
    seg_row('Suppliers with assignment consistency ≥ 0.90, %', lambda s: f(100 * k6[s]['share_agree_ge_0.9'], 1)),
]
# Table 5: hold-out variables
h = V['holdout_k6']
def pct(d, s): return f(100 * d[s], 1)
T['t5'] = [
    seg_row('Small business (SB) certified, %', lambda s: pct(h['sb_certified']['share'], s)) + [f"χ²(5) = {f(h['sb_certified']['chi2'], 1)}", f"V = {f(h['sb_certified']['cramers_v'], 2)}"],
    seg_row('DVBE certified, %', lambda s: pct(h['dvbe_certified']['share'], s)) + [f"χ²(5) = {f(h['dvbe_certified']['chi2'], 1)}", f"V = {f(h['dvbe_certified']['cramers_v'], 2)}"],
    seg_row('California address, %', lambda s: pct(h['in_state']['share'], s)) + [f"χ²(5) = {f(h['in_state']['chi2'], 1)}", f"V = {f(h['in_state']['cramers_v'], 2)}"],
    seg_row('Services share of spend, mean %', lambda s: pct(h['services_spend_share']['mean'], s)) + [f"H(5) = {f(h['services_spend_share']['H'], 1)}", f"ε² = {f(h['services_spend_share']['epsilon2'], 2)}"],
    seg_row('IT share of spend, mean %', lambda s: pct(h['it_spend_share']['mean'], s)) + [f"H(5) = {f(h['it_spend_share']['H'], 1)}", f"ε² = {f(h['it_spend_share']['epsilon2'], 2)}"],
    seg_row('Orders placed in June, mean %', lambda s: pct(h['june_record_share']['mean'], s)) + [f"H(5) = {f(h['june_record_share']['H'], 1)}", f"ε² = {f(h['june_record_share']['epsilon2'], 2)}"],
]
T['t5_p'] = {k: v['log10p'] for k, v in h.items()}
# Table 6: out-of-time skill
ot = {g: {k: v['skill'] for k, v in d.items()} for g, d in V['oot_table'].items()}
for g, d in V['audit']['oot_matched'].items(): ot.setdefault(g, d)
glab = [('ABC classes (3)', 'ABC spend classes', '3'), ('Spend sextiles (6)', 'Spend sextiles', '6'), ('Order-count sextiles', 'Order-count sextiles', '6'),
        ('Non-competitive-ratio sextiles', 'Non-competitive-ratio sextiles', '6'), ('Activity pattern (3)', 'Activity pattern', '3'),
        ('Spend sextiles x activity (18)', 'Spend sextiles \u00d7 activity', '18'), ('Order-count sextiles x activity', 'Order-count sextiles \u00d7 activity', '18'),
        ('Non-comp sextiles x activity', 'Non-competitive-ratio sextiles \u00d7 activity', '18'), ('K-Means K=4 segments', 'Behavioral segments, K = 4', '4'),
        ('K-Means K=6 segments', 'Behavioral segments, K = 6', '6'), ('Spend sextiles x K=6 (36)', 'Spend sextiles \u00d7 segments (K = 6)', '36'),
        ('K=6 x order-count sextiles', 'Order-count sextiles \u00d7 segments (K = 6)', '36'), ('K=6 x non-comp sextiles', 'Non-competitive-ratio sextiles \u00d7 segments (K = 6)', '36')]
T['t6'] = [[lab, ng] + [f(ot[g][t]) for t in ['retention', 'log_spend', 'log_orders', 'noncomp_retained']] for g, lab, ng in glab]
# Table 7: migration
mg = V['migration']; cnt = mg['counts']
T['t7'] = [[s] + [c(cnt[s][t]) for t in SEGS] + [f(100 * mg['stay_by_segment'][s], 1), f(100 * mg['exit_share'][s], 1)] for s in SEGS]
# Table 8: sensitivity
se = V['sensitivity']; fr = V['feature_reduction_k6']; nk4 = V['noise_k4']
T['t8'] = [
    ['Qualification: ≥ 5 orders and ≥ $1,000', c(se['threshold_5_1000']['n']), f(se['threshold_5_1000']['ari6_common']), f(se['threshold_5_1000']['ari4_common']), f(se['threshold_5_1000']['stab6'])],
    ['Qualification: ≥ 20 orders and ≥ $10,000', c(se['threshold_20_10000']['n']), f(se['threshold_20_10000']['ari6_common']), f(se['threshold_20_10000']['ari4_common']), f(se['threshold_20_10000']['stab6'])],
    ['Qualification: ≥ 10 orders and ≥ $25,000', c(se['threshold_10_25000']['n']), f(se['threshold_10_25000']['ari6_common']), f(se['threshold_10_25000']['ari4_common']), f(se['threshold_10_25000']['stab6'])],
    ['Non-competitive ratio: discretionary methods only', c(se['discretionary_noncomp_definition']['n']), f(se['discretionary_noncomp_definition']['ari6_common']), f(se['discretionary_noncomp_definition']['ari4_common']), f(se['discretionary_noncomp_definition']['stab6'])],
    ['SB/DVBE option treated as non-competitive', c(se['sbdvbe_as_noncompetitive']['n']), f(se['sbdvbe_as_noncompetitive']['ari6_common']), f(se['sbdvbe_as_noncompetitive']['ari4_common']), f(se['sbdvbe_as_noncompetitive']['stab6'])],
    ['Seven principal components (80% of variance)', c(N), f(fr['PCA, 7 components']['ari_vs_k6']), '–', f(fr['PCA, 7 components']['stab'])],
    ['Total spend removed (highest VIF, 6.85)', c(N), f(fr['VIF-reduced (11 features)']['ari_vs_k6']), '–', f(fr['VIF-reduced (11 features)']['stab'])],
    ['Gaussian noise, 5% of feature SD (mean of 20 runs)', c(N), f(n11['0.05']['ari']), f(nk4['0.05']['mean_ari']), '–'],
    ['Gaussian noise, 20% of feature SD (mean of 20 runs)', c(N), f(n11['0.2']['ari']), f(nk4['0.2']['mean_ari']), '–'],
]
# Appendix B: acquisition methods
cls_lab = {'competitive (code)': 'Competitive', 'exempt (statute/policy)': 'Exempt (statute or policy)', 'discretionary non-competitive': 'Discretionary non-competitive',
           'LPA vehicle': 'LPA vehicle', 'other non-competitive': 'Other'}
T['tB'] = [[m['Acquisition Method'], c(m['records']), f(m['spend_B'], 3), cls_lab[m['mclass']], 'Competitive' if m['mclass'] == 'competitive (code)' else 'Non-competitive'] for m in V['method_table']]
# Appendix C: four-segment labels vs six segments
ct = V['crosstab_k4_k6']; names = {1: 'High-value service contractors', 5: 'Enterprise-wide vendors', 2: 'Scaling suppliers', 4: 'Routine multi-year suppliers', 0: 'Episodic suppliers', 3: 'Card-based micro-purchase suppliers'}
idx = [1, 5, 2, 4, 0, 3]
T['tC'] = [[k4] + [c(ct[k4][str(i)]) for i in idx] + [c(sum(ct[k4].values()))] for k4 in ['Strategic', 'Core', 'Preferred', 'Transactional']]
# Appendix C2: notebook (original protocol) vs tie-corrected statistics for four-segment solution
kw = {r['feature']: r for r in V['reproduction']['kw_tie_corrected_k4']}
T['tC2'] = [[ft, f(kw[ft]['H_notebook'], 1), f(kw[ft]['H_tie_corrected'], 1)] for ft in kw]
# key scalars for text
K = {}
K['sample'] = V['sample']; K['noise_k6'] = n11; K['noise_k4'] = nk4
json.dump(T, open('tables_text.json', 'w'), indent=1, ensure_ascii=False)
for k, v in T.items():
    print(k); [print('  ', r) for r in (v if isinstance(v, list) else [v])]
