import sys,csv,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import run as b
import adaptive_v2 as v
import hybrid as old
from lazy_cache import LazyBank
out=Path(__file__).resolve().parent
def student(y,s2):
    h=b.linear(y,np.full_like(y.real,s2));var=0.
    for _ in range(25):
        d=np.abs(y-h@b.A.T)**2+var
        w=2/(s2+d)
        cov=np.linalg.inv(np.diag(1/b.pdp)[None,:,:]+np.einsum('pl,bp,pm->blm',b.A.conj(),w,b.A,optimize=True))
        h=np.einsum('blm,bm->bl',cov,(y*w)@b.A.conj())
        var=np.real(np.einsum('pl,blm,pm->bp',b.A,cov,b.A.conj(),optimize=True))
    return h
def run():
    rng=np.random.default_rng(3928701);b.rng=rng
    cells=[];raw=[];n=160;N,P,L=b.N,b.P,b.L
    methods=['nominal','independent_em','student_t','old_hybrid','iid_prior','proposed']
    start=time.monotonic()
    for snr in (0,10,20):
      s2=10**(-snr/10)
      cache=v.bank(s2)
      for case,n_tones in [('single',1),('two',2),('cluster',5)]:
        h=b.cn((n,L))*np.sqrt(b.pdp);hp=h@b.A.T
        f=np.empty((n,n_tones))
        if case=='cluster':
          center=rng.integers(P,size=n)*8
          f=center[:,None]+np.arange(-2,3)[None,:]+rng.uniform(-.49,.49,(n,n_tones))
        else:
          for j in range(n):f[j]=8*rng.choice(P,n_tones,replace=False)+rng.uniform(-.49,.49,n_tones)
        amp=b.cn((n,n_tones))*np.sqrt(s2*10**2.5/(n_tones if case=='cluster' else 1))
        waveform=np.sum(amp[:,:,None]*np.exp(2j*np.pi*f[:,:,None]*np.arange(N)[None,None,:]/N),axis=1)
        I=np.fft.fft(waveform,axis=1)[:,::8]/N
        y=hp+I+b.cn((n,P))*np.sqrt(s2)
        em=b.independent_em(y,s2);hy,_=old.hybrid(y,s2)
        prop,_,iid,_=v.infer(y,s2,em,cache)
        est=[b.linear(y,np.full_like(y.real,s2)),em,student(y,s2),hy,iid,prop]
        en=np.sum(np.abs(h)**2,axis=1);err=np.stack([np.sum(np.abs(x-h)**2,axis=1) for x in est],1)
        dB=10*np.log10(err.sum(0)/en.sum())
        for j in range(n):raw.append([case,snr,j,en[j],*err[j]])
        cells.append([case,snr,*dB,min(dB[:-1])-dB[-1]])
        print(case,snr,'NMSE',dB.round(3),'gain over strongest comparator',round(min(dB[:-1])-dB[-1],3),flush=True)
      del cache
    with open(out/'paired_errors.csv','w') as f:
      w=csv.writer(f);w.writerow(['case','snr','trial','energy',*methods]);w.writerows(raw)
    with open(out/'summary.csv','w') as f:
      w=csv.writer(f);w.writerow(['case','snr',*methods,'gain_best']);w.writerows(cells)
    print('mean differences',np.mean(np.array([r[2:-1] for r in cells]),axis=0),'seconds',time.monotonic()-start,flush=True)
if __name__=='__main__':run()
