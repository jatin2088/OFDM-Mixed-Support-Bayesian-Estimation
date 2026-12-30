import json,csv,time
import numpy as np
from pathlib import Path
import run as b
import hybrid as old
import adaptive_v2 as v
P,N=16,128
METHODS=['nominal_LMMSE','averaged_LMMSE','independent_EM','old_block','old_hybrid','adaptive','adaptive_hard','adaptive_iid','oracle']
def configure(F,p):
    A=F[::8]; C=np.diag(p);L=len(p)
    for mod in (b,old,v):
        mod.A,mod.C,mod.L=A,C,L
    b.pdp=p
def run():
    rng=np.random.default_rng(2659011);b.rng=rng
    rows=[];summ=[];start=time.monotonic()
    ix=np.array([k for k in range(N) if k%8])
    for profile in 'ABC':
      meta=json.loads(Path(f'external_profile/TDL-{profile}.json').read_text())
      delay=np.array(meta['delays'])*100e-9
      p=10**(np.array(meta['powers'])/10);p/=p.sum()
      F=np.exp(-2j*np.pi*np.arange(N)[:,None]*60e3*delay[None,:])
      configure(F,p)
      for snr in (10,20):
        s2=10**(-snr/10);cache=v.bank(s2)
        for arm,j,level in [('clean',0,0),('block4',4,18),('scatter5',5,22),('hetero4',4,20)]:
          trials=120
          h=b.cn((trials,len(p)))*np.sqrt(p)
          H=h@F.T
          mask=np.zeros((trials,P))
          for i in range(trials):
            if not j:continue
            if arm=='block4':
              s=rng.integers(P-j+1);idx=np.arange(s,s+j)
            else:idx=rng.choice(P,j,replace=False)
            mask[i,idx]=10**(rng.uniform(10,30,j)/10) if arm=='hetero4' else 10**(level/10)
          y=H[:,::8]+b.cn((trials,P))*np.sqrt(s2*(1+mask))
          em=b.independent_em(y,s2)
          block,_=b.mixture(y,s2);hyb,_=old.hybrid(y,s2)
          a,ah,ai,nc=v.infer(y,s2,em,cache)
          est=[b.linear(y,np.full_like(y.real,s2)),b.linear(y,np.full_like(y.real,s2*16)),
               em,block,hyb,a,ah,ai,b.linear(y,s2*(1+mask))]
          full=[x@F.T for x in est]
          den=np.sum(np.abs(H)**2,axis=1)
          err=np.stack([np.sum(np.abs(x-H)**2,axis=1) for x in full],1)
          # 112 data carriers; random QPSK symbols, same noise across methods
          bits=rng.integers(0,2,(trials,len(ix),2))
          X=((2*bits[:,:,0]-1)+1j*(2*bits[:,:,1]-1))/np.sqrt(2)
          variance=s2*(1+mask[:,ix//8]);noise=b.cn(X.shape)*np.sqrt(variance)
          r=X*H[:,ix]+noise
          clean=mask[:,ix//8]==0
          counts=[];counts_clean=[]
          for x in full:
             z=r*np.conj(x[:,ix])
             pred=np.stack((z.real>0,z.imag>0),axis=2)
             diff=pred!=bits
             counts.append(diff.sum(axis=(1,2)))
             counts_clean.append((diff*clean[:,:,None]).sum(axis=(1,2)))
          counts=np.stack(counts,1);counts_clean=np.stack(counts_clean,1)
          db=10*np.log10(err.sum(0)/den.sum())
          ber=counts.sum(0)/(trials*len(ix)*2)
          ber_clean=counts_clean.sum(0)/(2*clean.sum())
          for i in range(trials):
             rows.append([profile,snr,arm,i,den[i],*err[i],int(clean[i].sum()*2),*counts[i],*counts_clean[i]])
          summ.append([profile,snr,arm,*db,*ber,*ber_clean])
          print(profile,snr,arm,'NMSE',round(db[5],3),'gain vs strongest old',round(min(db[:5])-db[5],3),'BER',round(ber[5],4),flush=True)
        del cache
    path=Path('tdl_evaluation');path.mkdir(exist_ok=True)
    with (path/'errors.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['profile','snr','arm','trial','energy',*['nmse_'+m for m in METHODS],'clean_bits',*['bit_errors_'+m for m in METHODS],*['clean_bit_errors_'+m for m in METHODS]]);w.writerows(rows)
    with (path/'summary.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['profile','snr','arm',*['nmse_'+m for m in METHODS],*['ber_'+m for m in METHODS],*['ber_clean_'+m for m in METHODS]]);w.writerows(summ)
    print('runtime',time.monotonic()-start,flush=True)
if __name__=='__main__':run()
