# Builds the revised manuscript's figures, tables (CSV) and a single values file
# (paper_values_v2.json) from the saved outputs of the replication run and validation cells.
import json, pickle, numpy as np, pandas as pd, sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, '.')
from pipeline import load_raw, build_features, kmeans, FEAT
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9, 'axes.titlesize': 9.5,
                     'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
os.makedirs('fig', exist_ok=True); os.makedirs('tables', exist_ok=True)
S = pickle.load(open('repro/state.pkl', 'rb'))
v3, v4, v5, v6, v7, v8 = [json.load(open(f'out_v0{i}.json')) for i in (3, 4, 5, 6, 7, 8)]
X = S['X']; k6 = np.load('out_k6.npy'); N = len(X)
NAMES = {int(k): v for k, v in v7['names'].items()}; ORDER = v7['order']
SHORT = {'High-value service contractors': 'High-value\nservice\ncontractors', 'Enterprise-wide vendors': 'Enterprise-\nwide\nvendors',
         'Scaling suppliers': 'Scaling\nsuppliers', 'Routine multi-year suppliers': 'Routine\nmulti-year\nsuppliers',
         'Episodic suppliers': 'Episodic\nsuppliers', 'Card-based micro-purchase suppliers': 'Card-based\nmicro-\npurchase'}
FD = {'total_spend_log': 'Total spend (log)', 'invoice_count_log': 'Order count (log)', 'median_invoice_value_log': 'Median order value (log)',
      'active_fy_count': 'Active fiscal years', 'spend_growth': 'Spend growth', 'spend_volatility_cv': 'Spend volatility (CV)',
      'calcard_ratio': 'CalCard ratio', 'category_breadth_log': 'Category breadth (log)', 'department_breadth_log': 'Department breadth (log)',
      'lpa_ratio': 'LPA ratio', 'non_competitive_ratio': 'Non-competitive ratio', 'acquisition_diversity_log': 'Acquisition-method diversity (log)'}
V = {}

# ---------------- Figure 1: research design ----------------
fig, ax = plt.subplots(figsize=(6.5, 2.9)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 46)
def box(x, y, w, h, title, body, fc='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='black', lw=0.8))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=8.2, fontweight='bold')
    ax.text(x + w / 2, y + h - (9.6 if '\n' in title else 6.8), body, ha='center', va='top', fontsize=7.1, linespacing=1.25)
box(1, 26, 22, 18, 'Data', '335,489 purchase-order\nrecords, FY2012-13 to\nFY2014-15\n3,246 qualified suppliers', '#f2f2f2')
box(26, 26, 22, 18, 'Features', '12 behavioral features\nin five dimensions\nlog(1 + x), 1st/99th\npercentile clipping, z-scores', '#f2f2f2')
box(51, 26, 22, 18, 'Segmentation', 'Six algorithms\nK = 2 to 8 for K-Means\nK chosen by stability,\nnull test, minimum size', '#f2f2f2')
box(76, 26, 23, 18, 'Use', 'Segment profiles\nProcurement-route\ndecomposition\nManagement actions', '#f2f2f2')
for x0 in (23.8, 48.8, 73.8):
    ax.annotate('', xy=(x0 + 1.8, 35), xytext=(x0, 35), arrowprops=dict(arrowstyle='->', lw=0.9))
layers = [('Layer 1:\nInternal quality', 'Silhouette, DBI, CHI\nvs. permutation null'),
          ('Layer 2:\nStability', 'Partition ARI, cluster\nJaccard, supplier-level\nconsistency'),
          ('Layer 3:\nExternal validity', 'Hold-out variables not\nused in clustering'),
          ('Layer 4:\nOut-of-time validity', 'FY2012-14 features predict\nFY2014-15 outcomes;\nsegment migration')]
for i, (t, b) in enumerate(layers):
    box(1 + i * 24.7, 1, 23, 19, t, b)
ax.annotate('', xy=(62, 20.6), xytext=(62, 25.2), arrowprops=dict(arrowstyle='<->', lw=0.9))
ax.text(63, 22.9, 'validation', fontsize=7, style='italic', va='center')
plt.savefig('fig/fig1_design.png', bbox_inches='tight'); plt.close()

# ---------------- Figure 2: number of segments ----------------
sw = v4['k_sweep']; Ks = list(range(2, 9))
sil = [sw[str(k)]['sil'] for k in Ks]; nm = [sw[str(k)]['null_sil_mean'] for k in Ks]; nsd = [sw[str(k)]['null_sil_sd'] for k in Ks]
st = [sw[str(k)]['stab_mean'] for k in Ks]; ssd = [sw[str(k)]['stab_sd'] for k in Ks]
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.6))
a = axs[0]; a.fill_between(Ks, np.array(nm) - 2 * np.array(nsd), np.array(nm) + 2 * np.array(nsd), color='0.85', label='Permutation null (mean ± 2 SD)')
a.plot(Ks, nm, color='0.5', lw=0.9, ls='--'); a.plot(Ks, sil, 'o-', color='black', ms=4, lw=1.1, label='Observed')
a.set_xlabel('Number of segments (K)'); a.set_ylabel('Silhouette'); a.set_title('(a) Separation relative to a null')
a.legend(frameon=False, loc='lower right'); a.set_ylim(0, 0.30); a.set_xticks(Ks)
a = axs[1]; a.errorbar(Ks, st, yerr=ssd, fmt='o-', color='black', ms=4, lw=1.1, capsize=2.5)
a.axhline(0.80, color='0.4', ls=':', lw=1); a.text(4.0, 0.77, 'ARI = 0.80', fontsize=7, color='0.3', ha='center')
a.set_xlabel('Number of segments (K)'); a.set_ylabel('Subsampling ARI (mean ± SD)'); a.set_title('(b) Stability under 80% subsampling')
a.set_ylim(0.3, 1.05); a.set_xticks(Ks)
for a in axs: a.axvline(6, color='0.7', lw=6, alpha=0.35, zorder=0)
plt.tight_layout(); plt.savefig('fig/fig2_k_selection.png', bbox_inches='tight'); plt.close()
ksel = []
for k in Ks:
    r = sw[str(k)]; z = (r['sil'] - r['null_sil_mean']) / r['null_sil_sd']
    ksel.append({'K': k, 'silhouette': r['sil'], 'null_mean': r['null_sil_mean'], 'null_sd': r['null_sil_sd'], 'z': z,
                 'dbi': r['dbi'], 'chi': r['chi'], 'stab': r['stab_mean'], 'stab_sd': r['stab_sd'], 'min_size': r['min_size'],
                 'min_pct': 100 * r['min_size'] / N, 'gap': r['gap'],
                 'passes': bool(r['stab_mean'] >= 0.80 and z >= 2 and r['min_size'] >= 0.01 * N)})
pd.DataFrame(ksel).to_csv('tables/table_k_selection.csv', index=False); V['k_selection'] = ksel
V['gap'] = {str(k): {'gap': sw[str(k)]['gap'], 's_k': sw[str(k)]['s_k']} for k in range(1, 10)}

# ---------------- Figure 3: quality-stability map ----------------
rep = {k: {'mean_ari': v['mean'], 'std_ari': v['sd']} for k, v in json.load(open('out_v10.json')).items()}  # harmonized protocol
V['stability_original_notebook'] = S['BOOT']
k4 = {'K-Means': (0.150, rep['KMeans K=4']['mean_ari']), 'GMM': (0.093, rep['GMM']['mean_ari']),
      'Ward': (0.212, rep['Agglomerative K=4']['mean_ari']), 'Spectral': (0.281, rep['Spectral K=4']['mean_ari'])}
k6d = {'K-Means': (v5['algo_k6']['K-Means']['sil'], v5['algo_k6']['K-Means']['stab']), 'GMM': (v5['algo_k6']['GMM']['sil'], v5['algo_k6']['GMM']['stab']),
       'Ward': (v5['algo_k6']['Agglomerative Ward']['sil'], v5['algo_k6']['Agglomerative Ward']['stab']),
       'Spectral': (v5['algo_k6']['Spectral']['sil'], v5['algo_k6']['Spectral']['stab'])}
mk = {'K-Means': 'o', 'GMM': 's', 'Ward': '^', 'Spectral': 'D'}
fig, ax = plt.subplots(figsize=(4.6, 3.3))
for alg in mk:
    x4, y4 = k4[alg]; x6, y6 = k6d[alg]
    ax.annotate('', xy=(x6, y6), xytext=(x4, y4), arrowprops=dict(arrowstyle='->', color='0.6', lw=0.8))
    ax.scatter(x4, y4, marker=mk[alg], facecolor='white', edgecolor='black', s=38, zorder=3)
    if alg == 'K-Means': ax.text(x4 + 0.007, y4 - 0.01, 'K-Means K=4', fontsize=7.5)
    ax.scatter(x6, y6, marker=mk[alg], color='black', s=38, zorder=3)
    ax.text(x6 + (0.006 if alg != 'K-Means' else 0.007), y6 + (0.018 if alg != 'K-Means' else -0.025), alg + (' K=6' if alg=='K-Means' else ''), fontsize=7.5)
ax.scatter(0.177, rep['KMeans K=2']['mean_ari'], marker='o', facecolor='0.8', edgecolor='black', s=38, zorder=3)
ax.text(0.172, rep['KMeans K=2']['mean_ari'] + 0.002, 'K-Means K=2', fontsize=7.5, va='center', ha='right')
ax.scatter(0.054, rep['DBSCAN']['mean_ari'], marker='x', color='black', s=34)
ax.text(0.058, rep['DBSCAN']['mean_ari'] - 0.045, 'DBSCAN\n(19.3% unassigned)', fontsize=7)
ax.axhline(0.80, color='0.5', ls=':', lw=0.9)
ax.set_xlabel('Silhouette (higher is better)'); ax.set_ylabel('Subsampling ARI (higher is more stable)')
ax.set_xlim(0.03, 0.31); ax.set_ylim(0.2, 1.0)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec='black', label='K = 4'),
                   Line2D([], [], marker='o', ls='', color='black', label='K = 6')], frameon=False, loc='lower right')
plt.tight_layout(); plt.savefig('fig/fig3_quality_stability.png', bbox_inches='tight'); plt.close()

# ---------------- Figure 4: segment profiles (centroid z-scores) ----------------
C = np.array([X[k6 == l].mean(0) for l in ORDER])
fig, ax = plt.subplots(figsize=(6.5, 3.6))
Cc = np.clip(C, -2, 2)
im = ax.imshow(Cc.T, cmap='RdBu_r', vmin=-2, vmax=2, aspect='auto')
ax.set_xticks(range(6)); ax.set_xticklabels([SHORT[NAMES[l]] for l in ORDER], fontsize=7.3)
ax.set_yticks(range(12)); ax.set_yticklabels([FD[f] for f in FEAT], fontsize=7.5)
for i in range(6):
    for j in range(12):
        ax.text(i, j, f'{C[i, j]:.2f}', ha='center', va='center', fontsize=6.6, color='white' if abs(Cc[i, j]) > 1.2 else 'black')
cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label('Mean z-score (color clipped at ±2)', fontsize=7.5); cb.ax.tick_params(labelsize=7)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
plt.tight_layout(); plt.savefig('fig/fig4_segment_profiles.png', bbox_inches='tight'); plt.close()
V['centroids'] = {NAMES[l]: dict(zip(FEAT, map(float, C[i]))) for i, l in enumerate(ORDER)}

# ---------------- Figure 5: procurement route composition ----------------
ms = v7['k6_spend_share_by_method']; mb = v7['k6_spend_B_by_method']
cats = ['competitive', 'exempt', 'discretionary', 'LPA vehicle', 'other']
lab = {'competitive': 'Competitive methods', 'exempt': 'Exempt by statute or policy', 'discretionary': 'Discretionary non-competitive',
       'LPA vehicle': 'LPA vehicles (CMAS, MSA, other)', 'other': 'Other'}
col = {'competitive': '0.85', 'exempt': '0.25', 'discretionary': '0.55', 'LPA vehicle': 'white', 'other': '0.95'}
hatch = {'LPA vehicle': '////', 'other': ''}
fig, ax = plt.subplots(figsize=(6.5, 2.9))
names_o = [NAMES[l] for l in ORDER]
left = np.zeros(6)
for c in cats:
    vals = np.array([ms[n].get(c, 0) for n in names_o]) * 100
    ax.barh(range(6), vals, left=left, color=col[c], edgecolor='black', lw=0.5, hatch=hatch.get(c, ''), label=lab[c])
    left += vals
tot = {n: sum(mb[n].values()) for n in names_o}
ax.set_yticks(range(6)); ax.set_yticklabels([f'{n} (${tot[n]:.1f}B)' if tot[n] >= 0.1 else f'{n} (${tot[n]*1000:.0f}M)' for n in names_o], fontsize=7.5)
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('Share of segment spend (%)')
ax.legend(ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.42, -0.2), fontsize=7)
plt.tight_layout(); plt.savefig('fig/fig5_procurement_routes.png', bbox_inches='tight'); plt.close()
V['route_share'] = ms; V['route_spend_B'] = mb

# ---------------- Figure 6: out-of-time predictive skill ----------------
ot = {g: {t: {'skill': v[t]['skill']} for t in v} for g, v in v7['oot_table'].items()}
_m = json.load(open('out_v13.json'))['oot_matched']
for g_ in ['Order-count sextiles', 'Non-competitive-ratio sextiles']:
    ot[g_] = {t: {'skill': _m[g_][t]} for t in _m[g_]}
gorder = ['ABC classes (3)', 'Spend sextiles (6)', 'Order-count sextiles', 'Non-competitive-ratio sextiles', 'Activity pattern (3)', 'Spend sextiles x activity (18)', 'K-Means K=4 segments', 'K-Means K=6 segments', 'Spend sextiles x K=6 (36)']
glab = ['ABC classes', 'Spend sextiles', 'Order-count sextiles', 'Non-comp. ratio sextiles', 'Activity pattern', 'Spend sextiles × activity', 'Segments, K=4', 'Segments, K=6', 'Spend sextiles × K=6']
tl = {'retention': '(a) Retained\nin FY2014-15', 'log_spend': '(b) FY2014-15\nspend (log)', 'log_orders': '(c) FY2014-15\norder count (log)',
      'noncomp_retained': '(d) FY2014-15\nnon-competitive share'}
fig, axs = plt.subplots(1, 4, figsize=(6.6, 3.0), sharey=True)
shade = ['0.9'] * 6 + ['0.45', '0.1', '0.3']
for a, t in zip(axs, tl):
    vals = [ot[g][t]['skill'] for g in gorder]
    a.barh(range(9), vals, color=shade, edgecolor='black', lw=0.4)
    a.set_title(tl[t], fontsize=7.6); a.axvline(0, color='black', lw=0.6); a.set_xlim(-0.02, 0.78)
    for i, v in enumerate(vals): a.text(max(v, 0) + 0.012, i, f'{abs(v) if abs(v)<0.005 else v:.2f}', va='center', fontsize=6.2)
    a.tick_params(axis='x', labelsize=6.6); a.set_xticks([0, 0.25, 0.5, 0.75])
axs[0].set_yticks(range(9)); axs[0].set_yticklabels(glab, fontsize=7.0); axs[0].invert_yaxis()
fig.text(0.6, -0.02, 'Cross-validated skill score (1 − SSE/SST; Brier skill score for retention)', ha='center', fontsize=7.6)
plt.tight_layout(); plt.savefig('fig/fig6_out_of_time.png', bbox_inches='tight'); plt.close()

# ---------------- tables ----------------
k6t = v7['k6_table']
pd.DataFrame(k6t).T.to_csv('tables/table_segments_k6.csv')
alg = []
T1 = {'K-Means K=2': ('KMeans K=2', 2, 0, 0.177, 1.99, 623.6), 'K-Means K=4': ('KMeans K=4', 4, 0, 0.150, 1.75, 505.2),
      'DBSCAN': ('DBSCAN', 10, 628, 0.054, 1.26, 115.8), 'OPTICS': (None, 11, 1730, -0.059, 1.27, 74.2),
      'GMM K=4': ('GMM', 4, 0, 0.093, 2.54, 246.8), 'Agglomerative Ward K=4': ('Agglomerative K=4', 4, 0, 0.212, 1.53, 428.9),
      'Spectral K=4': ('Spectral K=4', 4, 0, 0.281, 1.40, 356.5)}
for name, (bk, nc, nn, s, d, c) in T1.items():
    alg.append({'algorithm': name, 'clusters': nc, 'unassigned': nn, 'unassigned_pct': 100 * nn / N, 'sil': s, 'dbi': d, 'chi': c,
                'stab': rep[bk]['mean_ari'] if bk else None, 'stab_sd': rep[bk]['std_ari'] if bk else None})
for name, key in [('K-Means K=6', 'K-Means'), ('GMM K=6', 'GMM'), ('Agglomerative Ward K=6', 'Agglomerative Ward'), ('Spectral K=6', 'Spectral')]:
    r = v5['algo_k6'][key]
    alg.append({'algorithm': name, 'clusters': 6, 'unassigned': 0, 'unassigned_pct': 0.0, 'sil': r['sil'], 'dbi': r['dbi'], 'chi': r['chi'],
                'stab': r['stab'], 'stab_sd': r['stab_sd'], 'min_size': r['min_size'], 'ari_vs_kmeans6': r['ari_vs_kmeans6']})
pd.DataFrame(alg).to_csv('tables/table_algorithms.csv', index=False); V['algorithms'] = alg

# out-of-time by segment with centroid-signature naming of the window solution
raw, _ = load_raw()
Ft, Xt, *_ = build_features(raw[raw['fy'].isin([2012, 2013])]); Ft = Ft.reset_index(drop=True)
lt6 = kmeans(Xt, 6, n_init=30)
Ct = pd.DataFrame([Xt[lt6 == l].mean(0) for l in range(6)], columns=FEAT)
def sig_names(Cdf):
    left = list(Cdf.index); nm = {}
    for feat, name, fn in [('calcard_ratio', 'Card-based micro-purchase suppliers', 'max'), ('spend_growth', 'Scaling suppliers', 'max'),
                           ('department_breadth_log', 'Enterprise-wide vendors', 'max'), ('median_invoice_value_log', 'High-value service contractors', 'max'),
                           ('active_fy_count', 'Episodic suppliers', 'min')]:
        s = Cdf.loc[left, feat]; l = s.idxmax() if fn == 'max' else s.idxmin(); nm[l] = name; left.remove(l)
    nm[left[0]] = 'Routine multi-year suppliers'; return nm
full_sig = sig_names(pd.DataFrame([X[k6 == l].mean(0) for l in range(6)], columns=FEAT))
assert all(full_sig[l] == NAMES[l] for l in range(6)), (full_sig, NAMES)
wn = sig_names(Ct)
fy14 = raw[raw['fy'] == 2014]
o_sp = fy14.groupby('Supplier Code')['price'].sum(); o_cnt = fy14.groupby('Supplier Code')['price'].size(); o_nc = fy14.groupby('Supplier Code')['is_noncompetitive'].mean()
d = pd.DataFrame({'seg': [wn[l] for l in lt6], 'sp14': Ft['Supplier Code'].map(o_sp).fillna(0).values,
                  'n14': Ft['Supplier Code'].map(o_cnt).fillna(0).values, 'nc14': Ft['Supplier Code'].map(o_nc).values,
                  'ncw': Ft['non_competitive_ratio'].values, 'spw': Ft['total_spend'].values})
d['ret'] = (d.sp14 > 0).astype(float)
oot_seg = {}
for n in [NAMES[l] for l in ORDER]:
    g = d[d.seg == n]; r = g[g.ret == 1]
    oot_seg[n] = {'n': int(len(g)), 'retention': float(g.ret.mean()), 'median_fy14_spend_retained': float(r.sp14.median()),
                  'median_fy14_orders_retained': float(r.n14.median()), 'median_nc_window': float(g.ncw.median()),
                  'median_nc_fy14_retained': float(r.nc14.median()), 'window_spend_share': float(g.spw.sum() / d.spw.sum())}
V['oot_by_segment'] = oot_seg; pd.DataFrame(oot_seg).T.to_csv('tables/table_oot_by_segment.csv')
print(pd.DataFrame(oot_seg).T.round(3))
# migration table with names (W1 solution is the same FY2012-14 window solution)
mig = v5['migration']; tc = pd.DataFrame(mig['transition_counts']).T
tc.index = [wn[int(i)] for i in tc.index]; tc.columns = [wn[int(c)] for c in tc.columns]
order_n = [NAMES[l] for l in ORDER]; tc = tc.reindex(index=order_n, columns=order_n).fillna(0).astype(int)
tc.to_csv('tables/table_migration_counts.csv'); print(tc)
V['migration'] = {'n_w1': mig['n_w1'], 'n_w2': mig['n_w2'], 'n_both': mig['n_both'], 'stay_share': mig['stay_share'],
                  'counts': tc.to_dict('index'),
                  'stay_by_segment': {n: float(tc.loc[n, n] / tc.loc[n].sum()) for n in order_n},
                  'exit_share': {wn[int(k)]: v for k, v in mig['exit_share_by_w1_segment'].items()},
                  'entrants': {wn[int(k)]: v for k, v in mig['entrants_by_w2_segment'].items()}}
# window-vs-full crosstab named
V['window_ari_vs_full'] = v7['window_ari_vs_full']

# ---------------- values file ----------------
V['sample'] = v3['inventory']
V['reproduction'] = {'table1_reproduced': True, 'kw_tie_corrected_k4': v3['kruskal'], 'calcard_d_pairs_k4': v3['calcard_d_pairs']}
V['k4_jaccard'] = v4['jaccard']; V['k4_assign'] = v4['assign_consistency']; V['k4_assign_all'] = v4['assign_consistency_all']
V['k6_landscape'] = v6['landscape']; V['k6_jaccard'] = {NAMES[int(r['k6'])]: {'mean': r['jaccard'], 'sd': r['jac_sd']} for r in v6['profile']}
V['k6_agree_all'] = v6['agree_overall']; V['k6_table'] = k6t; V['k6_abc'] = v7['k6_abc']; V['ari_k6_vs_abc'] = v7['ari_k6_vs_abc']
V['abc_sizes'] = v3['abc_sizes']; V['concentration_all'] = v3['concentration']['all']
V['crosstab_k4_k6'] = v6['crosstab_k4_k6']
V['holdout_k6'] = v7['k6_holdout']; V['top_categories_k6'] = v7['k6_top_categories']; V['kw_k6'] = v7['k6_kw']
V['oot_table'] = v7['oot_table']; V['oot_boot'] = v7['oot_boot']; V['oot_n'] = v7['oot_n']; V['oot_retention_rate'] = v7['oot_retention_rate']
V['oot_n_retained'] = v7['oot_n_retained']
V['feature_reduction_k6'] = v7['feature_reduction_k6']; V['vif'] = v4['vif']; V['high_corr_pairs'] = v4['high_corr_pairs']
V['ablation_null'] = v8; V['sensitivity'] = v5['sensitivity']
V['method_table'] = v3['method_table']
V['noise_k4'] = {str(k): v for k, v in S['NOISE'].items()}
V['dbscan'] = {'eps_base': S['eps_base'], 'eps_final': S['best_eps']}; V['optics_cv'] = S['cv_reach']
V['pca'] = {'var_pc1_pc2': float(S['cum_var'][1]), 'n80': int(np.argmax(S['cum_var'] >= 0.8) + 1), 'n90': int(np.argmax(S['cum_var'] >= 0.9) + 1)}
import re as _re
_log = open('repro/run_log.txt').read()
V['audit'] = json.load(open('out_v13.json'))
V['gmm_criterion'] = {k: float(v) for k, v in _re.findall(r'K=(\d): BIC=([\d.]+)', _log)}
V['k4_landscape'] = json.load(open('out_v01.json')); V['k4_rival'] = json.load(open('out_v02.json'))
_mt = pd.DataFrame(v3['method_table']); _tot = _mt['spend_B'].sum()
V['route_totals_all'] = {k: {'spend_B': float(g['spend_B'].sum()), 'share': float(g['spend_B'].sum() / _tot)} for k, g in _mt.groupby('mclass')}
V['k4_core_noncomp'] = {'noncomp_spend_B': v3['core_noncomp_spend_B'], 'exempt_spend_B': v3['core_exempt_spend_B'],
                        'discretionary_spend_B': v3['core_discretionary_spend_B'], 'exempt_share': v3['core_exempt_spend_B'] / v3['core_noncomp_spend_B']}
json.dump(V, open('paper_values_v2.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print('saved')
