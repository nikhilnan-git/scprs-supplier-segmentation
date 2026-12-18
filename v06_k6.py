# Validation/extension cell: K-Means K=6 deep-dive (landscape across seeds, cluster-wise Jaccard,
# profiles on clustering features and hold-out variables, nesting with K=4)
import pickle, json, numpy as np, pandas as pd, sys, itertools
sys.path.insert(0,'.')
from pipeline import kmeans, ari, silhouette, dist_matrix, FEAT
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
S=pickle.load(open('repro/state.pkl','rb')); X=S['X']; km4=S['km4']; F=S['F'].reset_index(drop=True); SEG=S['SEG_NAMES']
N=len(X); D=dist_matrix(X)
k6,C6,W6=kmeans(X,6,n_init=30,seed=2024,return_centers=True)
OUT={'inertia_ref':W6}
land=[]
for seed in range(1,31):
    L,C,W=kmeans(X,6,n_init=30,seed=seed,return_centers=True); land.append((seed,W,ari(k6,L)))
land=np.array(land); OUT['landscape']={'share_ari_gt_0.99':float((land[:,2]>0.99).mean()),'min_ari':float(land[:,2].min()),
  'best_inertia':float(land[:,1].min()),'ref_is_best':bool(W6<=land[:,1].min()+1e-6)}
print('landscape',OUT['landscape']); print(np.round(land[np.argsort(land[:,1])][:12],3))
# cluster-wise Jaccard (100 subsamples, 80%)
rng=np.random.RandomState(2024); jac={l:[] for l in range(6)}; agree=np.zeros(N)
perms=list(itertools.permutations(range(6)))
for it in range(100):
    idx=rng.choice(N,int(N*0.8),replace=False); Xs=X[idx]; sl=kmeans(Xs,6,n_init=10)
    for l in range(6):
        A=set(np.where(k6[idx]==l)[0]); jac[l].append(max(len(A&set(np.where(sl==m)[0]))/len(A|set(np.where(sl==m)[0])) for m in np.unique(sl)))
    su=np.unique(sl); Cs=np.array([Xs[sl==m].mean(0) for m in su]); proj=np.argmin(((X[:,None]-Cs[None])**2).sum(2),axis=1)
    M=np.array([[((proj==m)&(k6==r)).sum() for r in range(6)] for m in range(len(su))])
    best=max(perms,key=lambda p: sum(M[m,p[m]] for m in range(len(su))))
    agree+=(np.array([best[m] for m in proj])==k6)
agree/=100
F['k6']=k6; F['k4']=[SEG[l].split()[0] for l in km4]; F['agree6']=agree
prof_cols=['total_spend','invoice_count','median_invoice_value','active_fy_count','spend_growth','spend_volatility_cv','calcard_ratio','category_breadth','department_breadth','lpa_ratio','non_competitive_ratio','acquisition_diversity']
P=F.groupby('k6')[prof_cols].median()
P['n']=F.groupby('k6').size(); P['pct_sup']=P['n']/N*100
P['pct_spend']=F.groupby('k6')['total_spend'].sum()/F['total_spend'].sum()*100
P['mean_lpa']=F.groupby('k6')['lpa_ratio'].mean(); P['mean_calcard']=F.groupby('k6')['calcard_ratio'].mean()
P['jaccard']=[np.mean(jac[l]) for l in range(6)]; P['jac_sd']=[np.std(jac[l]) for l in range(6)]
P['agree_mean']=F.groupby('k6')['agree6'].mean(); P['share_agree_ge_0.9']=F.groupby('k6')['agree6'].apply(lambda s:(s>=0.9).mean())
print(P.round(3).T)
Cz=pd.DataFrame(C6,columns=FEAT).round(2); print(Cz.T)
print(pd.crosstab(F['k4'],F['k6']))
H=pd.read_csv('out_holdout_supplier.csv').set_index('Supplier Code')
F2=F.set_index('Supplier Code').join(H.drop(columns=['segment']))
print(F2.groupby('k6')[['services_spend_share','it_spend_share','june_record_share','exempt_record_share','discretionary_record_share','sb_certified','dvbe_certified','in_state']].mean().round(3).T)
print(F2.groupby('k6')[['services_spend_share','exempt_record_share','discretionary_record_share']].median().round(3).T)
print('overall share agree>=0.9', (agree>=0.9).mean(), 'mean', agree.mean())
OUT['profile']=P.reset_index().to_dict('records'); OUT['centroids']=Cz.to_dict('index')
OUT['crosstab_k4_k6']=pd.crosstab(F['k4'],F['k6']).to_dict('index')
OUT['agree_overall']={'share_ge_0.9':float((agree>=0.9).mean()),'mean':float(agree.mean()),'share_lt_0.6':float((agree<0.6).mean())}
np.save('out_k6.npy',k6); np.save('out_agree6.npy',agree)
json.dump(OUT,open('out_v06.json','w'),indent=1,default=float)
