# Validation cell: K-Means K=4 solution landscape (does the reported partition reproduce across seeds?)
import pickle, numpy as np, sys
sys.path.insert(0,'.')
from pipeline import kmeans, ari, silhouette, dist_matrix
S=pickle.load(open('repro/state.pkl','rb')); X=S['X']; km4=S['km4']
D=dist_matrix(X)
res=[]
for seed in range(1,41):
    L,C,inert=kmeans(X,4,n_init=30,seed=seed,return_centers=True)
    res.append((seed,inert,ari(km4,L),silhouette(L,D)))
_,_,inert0=kmeans(X,4,n_init=30,seed=2024,return_centers=True)
print('reference seed 2024 inertia', round(inert0,1))
for r in sorted(res,key=lambda r:r[1]): print('seed %2d inertia %.1f ARI_vs_ref %.3f sil %.3f'%r)
aris=np.array([r[2] for r in res]); 
print('share of seeds reproducing ref (ARI>0.99):', (aris>0.99).mean())
import json
json.dump({'ref_inertia':float(inert0),'runs':[{'seed':int(r[0]),'inertia':float(r[1]),'ari':float(r[2]),'sil':float(r[3])} for r in res],
           'n_seeds':len(res),'n_ari_ge_0.97':int((aris>=0.97).sum()),'n_ari_lt_0.80':int((aris<0.80).sum()),
           'min_ari_rivals':float(aris[aris<0.80].min()),'max_ari_rivals':float(aris[aris<0.80].max()),
           'max_rel_inertia_gap_rivals':float(max((r[1]-inert0)/inert0 for r in res if r[2]<0.80))},open('out_v01.json','w'),indent=1)
