# Validation cell: noise injection for K=6 (same protocol as notebook cell 26)
import pickle, json, numpy as np, sys
sys.path.insert(0,'.')
from pipeline import kmeans, silhouette, dist_matrix, ari
S=pickle.load(open('repro/state.pkl','rb')); X=S['X']; k6=np.load('out_k6.npy'); out={}
for nl in [0.05,0.10,0.15,0.20]:
    r=np.random.RandomState(2024+int(nl*100)); s=[];a=[]
    for _ in range(20):
        Xn=X+r.randn(*X.shape)*nl; L=kmeans(Xn,6,n_init=5); s.append(silhouette(L,dist_matrix(Xn))); a.append(ari(k6,L))
    out[str(nl)]={'sil':float(np.mean(s)),'sil_sd':float(np.std(s)),'ari':float(np.mean(a)),'ari_sd':float(np.std(a))}; print(nl,out[str(nl)],flush=True)
json.dump(out,open('out_v11.json','w'),indent=1)
