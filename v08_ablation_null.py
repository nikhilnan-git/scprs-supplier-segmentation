# Validation cell: feature ablation at K=4 (original) and K=6 judged by silhouette in excess of a
# permutation null computed in the same reduced space (removes the mechanical dimension effect)
import pickle, json, numpy as np, sys
sys.path.insert(0,'.')
from pipeline import kmeans, silhouette, dist_matrix, ari, FEAT
S=pickle.load(open('repro/state.pkl','rb')); X=S['X']; k6=np.load('out_k6.npy'); km4=S['km4']
def null(Xm,k,B=10,seed=7):
    r=np.random.RandomState(seed); v=[]
    for _ in range(B):
        Xp=np.column_stack([r.permutation(Xm[:,j]) for j in range(Xm.shape[1])]); v.append(silhouette(kmeans(Xp,k,n_init=5),dist_matrix(Xp)))
    return float(np.mean(v))
OUT={}
for k,ref in [(4,km4),(6,k6)]:
    base_s=silhouette(ref,dist_matrix(X)); base_n=null(X,k); res={}
    for fi,f in enumerate(FEAT):
        Xa=np.delete(X,fi,axis=1); L=kmeans(Xa,k,n_init=10); s=silhouette(L,dist_matrix(Xa)); n=null(Xa,k)
        res[f]={'d_sil':s-base_s,'d_excess':(s-n)-(base_s-base_n),'ari_vs_full':ari(ref,L)}
        print(k,f,{a:round(b,3) for a,b in res[f].items()},flush=True)
    OUT[k]={'base_sil':base_s,'base_null':base_n,'ablation':res}
json.dump(OUT,open('out_v08.json','w'),indent=1)
