import sys,time,csv,os,itertools
import numpy as np
from scipy.special import softmax
from pathlib import Path
import run as base
import hybrid as old
P,L,A,C=base.P,base.L,base.A,base.C
ALL=np.arange(1<<P,dtype=np.uint32)
BITS=(ALL[:,None]>>np.arange(P,dtype=np.uint32))&1
COUNT=BITS.sum(1)
# Exact mixed support distribution; condition nonempty states on each family.
iid=(.2**COUNT)*(.8**(P-COUNT));iid[0]=0;iid/=iid.sum()
T=np.array([[.9125,.0875],[.35,.65]]) # stationary Pr(active)=.2
markov=np.where(BITS[:,0]==1,.2,.8)*np.prod(T[BITS[:,:-1],BITS[:,1:]],axis=1)
markov[0]=0;markov/=markov.sum()
prior=.3*iid+.3*markov;prior[0]=.4
ind=.6*iid;ind[0]=.4
# three powers, clean counted across each power with same conditional model.
small_prior=np.zeros(len(ALL)); small_prior[0]=.4
small_block=[sum(1<<i for i in range(s,s+w)) for w in range(1,6) for s in range(P-w+1)]
small_sparse=ALL[(COUNT>=1)&(COUNT<=3)]
small_prior[small_block]+=.3/len(small_block)
small_prior[small_sparse]+=.3/len(small_sparse)
prior=.5*prior+.5*small_prior
logprior=np.log(prior/3)
logiid=np.log(ind/3)
contiguous=np.array([sum(1<<i for i in range(s,s+w)) for w in range(1,P+1) for s in range(P-w+1)],dtype=np.uint32)
subset_bits=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.uint32)
METHODS=base.METHODS+['old_hybrid','old_hard','adaptive','adaptive_hard','adaptive_iid','oracle_actual']
ARMS=[('clean',0,0,False,False),('block15',3,15,False,False),('block25',5,25,False,False),('scatter25',3,25,True,False),('scatter4_25',4,25,True,False),('scatter6_18',6,18,True,False),('hetero4',4,20,True,False),('shifted_pdp',3,15,False,True)]
def bank(s2):
    start=time.monotonic()
    # Cache 3*65536 covariance inverses and channel-gain matrices. Batch multithreaded linear algebra.
    prec=np.empty((3,len(ALL),P,P),np.complex64)
    ld=np.empty((3,len(ALL)),np.float64)
    gain=np.empty((3,len(ALL),L,P),np.complex64)
    for j,power in enumerate((10.,100.,1000.)):
      for i in range(0,len(ALL),4096):
        sl=slice(i,i+4096)
        S=(A@C@A.conj().T)[None,:,:]+np.eye(P)[None,:,:]*(s2*(1+power*BITS[sl]))[:,None,:]
        inv=np.linalg.inv(S)
        prec[j,sl]=inv
        ld[j,sl]=np.linalg.slogdet(S)[1]
        gain[j,sl]=np.einsum('li,kij->klj',C@A.conj().T,inv,optimize=True)
    print('cache',s2,round(time.monotonic()-start,2),flush=True)
    return prec,ld,gain
def infer(y,s2,em,cache,exact=False):
    prec,ld,gain=cache
    means=[];maps=[];iids=[];num_candidates=[]
    nom=np.abs(y@prec[0,0].T)**2 / np.real(np.diag(prec[0,0]))[None,:]
    res=np.abs(y-em@A.T)**2
    suspect=[np.argsort(score,axis=1)[:,-8:] for score in [nom,res]]
    for i,Y in enumerate(y):
      if exact: idx=ALL
      else:
        ss=[(subset_bits*(1<<s[i])).sum(1,dtype=np.uint32) for s in suspect]
        idx=np.unique(np.concatenate([*ss,contiguous,ALL[COUNT<=3]]))
      J=prec[:,idx]
      q=np.real(np.einsum('i,pkij,j->pk',Y.conj(),J,Y,optimize=True))
      l=-ld[:,idx]-q
      score=l+logprior[idx][None,:]
      score_iid=l+logiid[idx][None,:]
      h=np.einsum('pkli,i->pkl',gain[:,idx],Y,optimize=True)
      post=softmax(score,axis=None);post_iid=softmax(score_iid,axis=None)
      means.append(np.einsum('pk,pkl->l',post,h))
      maps.append(h.reshape(-1,L)[score.argmax()])
      iids.append(np.einsum('pk,pkl->l',post_iid,h))
      num_candidates.append(len(idx)*3)
    return np.array(means),np.array(maps),np.array(iids),np.array(num_candidates)
def generate(arm,width,inr,scatter,shift,trials,s2):
    p=np.exp(-np.arange(L)/(4.0 if shift else 1.8));p/=p.sum()
    h=base.cn((trials,L))*np.sqrt(p)
    mask=np.zeros((trials,P))
    if width:
      for j in range(trials):
        if scatter:idx=base.rng.choice(P,width,replace=False)
        else:
            start=base.rng.integers(P-width+1);idx=np.arange(start,start+width)
        mask[j,idx]=10**(inr/10) if arm!='hetero4' else 10**(base.rng.uniform(10,30,width)/10)
    y=h@A.T+base.cn((trials,P))*np.sqrt(s2*(1+mask))
    return h,y,mask,p
def experiment(seed,trials,name,check_exact=False):
    base.rng=np.random.default_rng(seed);rows=[];summ=[];exact_rows=[]
    t=time.monotonic()
    for snr in (0,10,20):
      s2=10**(-snr/10);cache=bank(s2)
      for arm,width,inr,scatter,shift in ARMS:
        h,y,mask,p=generate(arm,width,inr,scatter,shift,trials,s2)
        soft,hard=base.mixture(y,s2)
        em=base.independent_em(y,s2)
        hs,hh=old.hybrid(y,s2)
        a,ah,ai,nc=infer(y,s2,em,cache)
        est=[y@A.conj()/P,base.linear(y,np.full_like(y.real,s2)),base.linear(y,np.full_like(y.real,s2*16)),
             em,hard,soft,base.linear(y,s2*(1+mask)),hs,hh,a,ah,ai,base.linear(y,s2*(1+mask))]
        den=np.sum(np.abs(h)**2,axis=1)
        err=np.stack([np.sum(np.abs(z-h)**2,axis=1) for z in est],1)
        db=10*np.log10(err.sum(0)/den.sum())
        realistic=[0,1,2,3,4,5,7,8]
        best=min(realistic,key=lambda j:db[j])
        summ.append([arm,snr,*db,METHODS[best],db[best]-db[9],float(np.mean(nc))])
        for i in range(trials):rows.append([arm,snr,i,den[i],*err[i],nc[i]])
        print(arm,snr,round(db[9],3),'vs original best',round(db[best]-db[9],3),flush=True)
        if check_exact:
          # exact reference on first 6 fixed-index observations per arm/SNR; not used to choose the method
          k=6
          ae,_,_,_=infer(y[:k],s2,em[:k],cache,exact=True)
          for i in range(k):
            exact_rows.append([arm,snr,i,float(np.sum(np.abs(ae[i]-h[i])**2)),float(err[i,9]),float(np.sum(np.abs(a[i]-ae[i])**2)),float(np.sum(np.abs(ae[i])**2))])
      del cache
    path=Path(name);path.mkdir(exist_ok=True)
    with (path/'errors.csv').open('w') as f:
      w=csv.writer(f);w.writerow(['arm','snr','trial','energy',*METHODS,'candidates']);w.writerows(rows)
    with (path/'summary.csv').open('w') as f:
      w=csv.writer(f);w.writerow(['arm','snr',*METHODS,'best_original','gain_db','candidate_mean']);w.writerows(summ)
    if exact_rows:
      with (path/'exact_reference.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['arm','snr','trial','exact_error','approx_error','difference_energy','exact_estimate_energy']);w.writerows(exact_rows)
    gains={arm:float(np.mean([r[-2] for r in summ if r[0]==arm])) for arm,*_ in ARMS}
    other=[0,1,2,3,4,5,7,8]
    nonclean=[r for r in summ if r[0]!='clean']
    avg_by=[np.mean([r[2+j] for r in nonclean]) for j in other]
    aggregate=min(avg_by)-np.mean([r[2+9] for r in nonclean])
    g4=np.mean([r[2+7]-r[2+9] for r in summ if r[0]=='scatter4_25'])
    clean=np.mean([r[2+1]-r[2+9] for r in summ if r[0]=='clean'])
    result=min(gains.values())>=-.5 and aggregate>=.5 and g4>=1 and clean>=-.5
    print('GAIN',gains,'global',aggregate,'scatter4',g4,'clean',clean,'GATE',result,'runtime',time.monotonic()-t,flush=True)
    return result
if __name__=='__main__':
    if sys.argv[1:]==['confirm']:
      experiment(95528471,400,'adaptive_v2_confirmation',True)
    else:
      experiment(710109,180,'adaptive_v2_development')
