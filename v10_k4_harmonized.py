# Validation cell: stability of the original K=4 (and K=2, DBSCAN) configurations under the harmonized
# protocol used for all other results (fresh RandomState(2024) subsample sequence per algorithm).
import pickle, json, numpy as np, sys
sys.path.insert(0,'.')
from pipeline import ari, dist_matrix
S=pickle.load(open('repro/state.pkl','rb')); X=S['X']; N=len(X); D=dist_matrix(X)
nb=json.load(open('SCPRS_Replication.ipynb')); ns={'np':np}
for ci in (13,14): exec(''.join(nb['cells'][ci]['source']),ns)
km,gm,wd,spc,dbs=ns['kmeans'],ns['gmm'],ns['ward_linkage'],ns['spectral'],ns['dbscan_from_dist']
A=[('KMeans K=2',S['km2'],lambda Xs,Di:km(Xs,2,n_init=10)),('KMeans K=4',S['km4'],lambda Xs,Di:km(Xs,4,n_init=10)),
   ('DBSCAN',S['best_db'],lambda Xs,Di:dbs(Di,S['best_eps'],5)),('GMM',S['best_gm'],lambda Xs,Di:gm(Xs,4,max_iter=40)),
   ('Agglomerative K=4',S['agg'],lambda Xs,Di:wd(Xs,4,subsample=600)),('Spectral K=4',S['sp'],lambda Xs,Di:spc(Xs,4,subsample=600))]
out={}
for name,base,fn in A:
    rng=np.random.RandomState(2024); a=[]
    for _ in range(30):
        idx=rng.choice(N,int(N*0.8),replace=False); Xs=X[idx]; sl=fn(Xs,D[np.ix_(idx,idx)]); su=np.unique(sl[sl>=0])
        if len(su)<2: a.append(0.0); continue
        Cs=np.array([Xs[sl==l].mean(0) for l in su]); a.append(ari(base,su[np.argmin(((X[:,None]-Cs[None])**2).sum(2),axis=1)]))
    out[name]={'mean':float(np.mean(a)),'sd':float(np.std(a))}; print(name,out[name],flush=True)
json.dump(out,open('out_v10.json','w'),indent=1)
