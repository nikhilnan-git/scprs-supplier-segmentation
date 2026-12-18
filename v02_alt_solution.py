# Validation cell: where do the reference and the near-equivalent rival K=4 solutions differ?
import pickle, numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from pipeline import kmeans, ari, FEAT
S=pickle.load(open('repro/state.pkl','rb')); X=S['X']; km4=S['km4']; F=S['F']; SEG=S['SEG_NAMES']
alt=kmeans(X,4,n_init=30,seed=5)
ref_names=np.array([SEG[l].split()[0] for l in km4])
ct=pd.crosstab(pd.Series(ref_names,name='reference'),pd.Series(alt,name='rival'))
print(ct)
# profile rival clusters on raw medians
cols=['total_spend','invoice_count','active_fy_count','department_breadth','non_competitive_ratio','calcard_ratio','lpa_ratio','spend_growth','spend_volatility_cv']
P=F[cols].copy(); P['rival']=alt; P['ref']=ref_names
print(P.groupby('rival')[cols].median().round(3))
print(P.groupby('ref')[cols].median().round(3))
# centroids in z-space
for name,lab in [('ref',km4),('rival',alt)]:
    C=pd.DataFrame([X[lab==l].mean(0) for l in np.unique(lab)],columns=FEAT).round(2)
    C['n']=[ (lab==l).sum() for l in np.unique(lab)]
    print(name); print(C.T)
import json
json.dump({'crosstab_ref_vs_rival':{k:{str(c):int(v) for c,v in d.items()} for k,d in ct.to_dict('index').items()},
           'core_moved':int(ct.loc['Core',0])},open('out_v02.json','w'),indent=1)
