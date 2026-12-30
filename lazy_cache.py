"""Bounded on-demand factor cache; exactly same candidate score and prior as adaptive_v2."""
import numpy as np
from scipy.special import softmax
from collections import OrderedDict
import adaptive_v2 as v
import run as b
from time import perf_counter
import csv
class LazyBank:
    def __init__(self,s2,capacity=4096):
        self.s2=s2
        self.capacity=capacity
        self.cache=OrderedDict()
        self.ncomputed=0
        self.nom=np.linalg.inv(v.A@v.C@v.A.conj().T+np.eye(v.P)*s2)
    def get(self,idx):
        missing=[int(i) for i in idx if int(i) not in self.cache]
        if missing:
            # Compute all three powers for only supports requested by this batch.
            D=self.s2*(1+np.array([10.,100.,1000.])[:,None,None]*v.BITS[missing][None,:,:])
            S=(v.A@v.C@v.A.conj().T)[None,None,:,:]+np.eye(v.P)[None,None,:,:]*D[:,:,None,:]
            inv=np.linalg.inv(S)
            ld=np.linalg.slogdet(S)[1]
            G=np.einsum('li,pkij->pklj',v.C@v.A.conj().T,inv,optimize=True)
            for j,key in enumerate(missing):
                self.cache[key]=(inv[:,j].astype(np.complex64),ld[:,j],G[:,j].astype(np.complex64))
            self.ncomputed+=len(missing)
        # Extract before eviction to preserve all candidate contributions.
        arrays=[self.cache[int(i)] for i in idx]
        for i in idx:self.cache.move_to_end(int(i))
        while len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return tuple(np.stack([e[k] for e in arrays],axis=1) for k in range(3))
    def predict(self,y,em):
        nom=np.abs(y@self.nom.T)**2/np.real(np.diag(self.nom))[None,:]
        res=np.abs(y-em@v.A.T)**2
        top=[np.argsort(s,axis=1)[:,-8:] for s in (nom,res)]
        result=[]
        for n,Y in enumerate(y):
            ss=[(v.subset_bits*(1<<s[n])).sum(1,dtype=np.uint32) for s in top]
            idx=np.unique(np.concatenate([*ss,v.contiguous,v.ALL[v.COUNT<=3]]))
            J,ld,G=self.get(idx)
            score=-ld-np.real(np.einsum('i,pkij,j->pk',Y.conj(),J,Y,optimize=True))+v.logprior[idx][None,:]
            h=np.einsum('pkli,i->pkl',G,Y,optimize=True)
            result.append(np.einsum('pk,pkl->l',softmax(score,axis=None),h))
        return np.array(result)
def test():
    b.rng=np.random.default_rng(385280)
    rows=[]
    for snr in [0,10,20]:
        s2=10**(-snr/10)
        h,y,mask,p=v.generate('scatter4_25',4,25,True,False,80,s2)
        em=b.independent_em(y,s2)
        t=perf_counter();full=v.bank(s2);full_build=perf_counter()-t
        t=perf_counter();a,*_=v.infer(y,s2,em,full);full_predict=perf_counter()-t
        del full
        t=perf_counter();lazy=LazyBank(s2);b2=lazy.predict(y,em);lazy_time=perf_counter()-t
        delta=np.max(np.abs(a-b2))
        # Compare the predictions, not just aggregate scores.
        assert np.allclose(a,b2,atol=2e-5,rtol=2e-5), (snr,delta)
        actual_cache_bytes=sum(sum(q.nbytes for q in z) for z in lazy.cache.values())
        rows.append([snr,80,full_build,full_predict,lazy_time,delta,lazy.ncomputed,len(lazy.cache),actual_cache_bytes])
        print(rows[-1],flush=True)
    with open('lazy_cache_benchmark.csv','w') as f:
        w=csv.writer(f);w.writerow(['snr','n','full_bank_build_s','full_bank_predict_s','lazy_cache_total_s','max_absolute_difference','supports_computed','cache_support_count','array_bytes']);w.writerows(rows)
if __name__=='__main__':test()
