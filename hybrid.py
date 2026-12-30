import itertools, numpy as np, time, csv
from scipy.special import softmax
from pathlib import Path
import run as base
A,C,P,L=base.A,base.C,base.P,base.L
powers=(10.,100.,1000.)
block=[tuple(range(s,s+w)) for w in range(1,6) for s in range(P-w+1)]
sparse=[idx for w in range(1,4) for idx in itertools.combinations(range(P),w)]
priors={((),0.):.4}
for family in [block,sparse]:
  for idx in family:
    for pw in powers:
      key=(idx,pw); priors[key]=priors.get(key,0)+.3/(len(family)*3)
mask=np.array([np.array([pw if j in idx else 0 for j in range(P)]) for idx,pw in priors])
log_prior=np.log(np.array(list(priors.values())))
def hybrid(y,s2):
    S=(A@C@A.conj().T)[None,:,:]+np.eye(P)[None,:,:]*(s2*(1+mask))[:,None,:]
    inv=np.linalg.inv(S)
    logdet=np.linalg.slogdet(S)[1]
    soft=[]; hard=[]
    for Y in np.array_split(y, max(1,len(y)//100)):
        v=np.einsum('kij,bj->bki',inv,Y,optimize=True)
        q=np.real(np.einsum('bi,bki->bk',Y.conj(),v,optimize=True))
        score=log_prior[None,:]-logdet[None,:]-q
        post=softmax(score,axis=1)
        hh=np.einsum('li,bki->bkl',C@A.conj().T,v,optimize=True)
        soft.append(np.einsum('bk,bkl->bl',post,hh,optimize=True))
        hard.append(hh[np.arange(len(Y)),score.argmax(1)])
    return np.concatenate(soft),np.concatenate(hard)
def run():
    start=time.monotonic()
    trials=600
    base.rng=np.random.default_rng(824810)
    rows=[]; summary=[]
    arms=base.ARMS+[('scatter4_25',4,25,True,False)]
    methods=base.METHODS+['hybrid_soft','hybrid_hard']
    for arm,width,inr,scatter,shift in arms:
      for snr in (0,10,20):
        s2=10**(-snr/10)
        p=np.exp(-np.arange(L)/(4.0 if shift else 1.8));p/=p.sum()
        h=base.cn((trials,L))*np.sqrt(p)
        m=np.zeros((trials,P))
        if width:
          for j in range(trials):
            if scatter: idx=base.rng.choice(P,width,replace=False)
            else:
              a=base.rng.integers(P-width+1);idx=np.arange(a,a+width)
            m[j,idx]=10**(inr/10)
        y=h@A.T+base.cn((trials,P))*np.sqrt(s2*(1+m))
        soft,hard=base.mixture(y,s2)
        hs,hh=hybrid(y,s2)
        est=[y@A.conj()/P,base.linear(y,np.full_like(y.real,s2)),
             base.linear(y,np.full_like(y.real,s2*16)),base.independent_em(y,s2),
             hard,soft,base.linear(y,s2*(1+m)),hs,hh]
        e=np.stack([np.sum(np.abs(x-h)**2,axis=1) for x in est],1)
        den=np.sum(np.abs(h)**2,axis=1)
        db=10*np.log10(e.sum(0)/den.sum())
        for i in range(trials):rows.append([arm,snr,i,den[i],*e[i]])
        summary.append([arm,snr,*db,min(db[:6])-db[7],db[3]-db[7],db[5]-db[7],db[8]-db[7]])
        print(arm,snr,'hybrid',round(db[7],3),'vs best',round(min(db[:6])-db[7],3),flush=True)
    path=Path('hybrid_evaluation'); path.mkdir(exist_ok=True)
    with (path/'paired_errors.csv').open('w') as f:
      w=csv.writer(f);w.writerow(['arm','snr','trial','energy',*methods]);w.writerows(rows)
    with (path/'summary.csv').open('w') as f:
      w=csv.writer(f);w.writerow(['arm','snr',*methods,'gain_best_original','gain_independent','gain_interval','gain_same_prior_hard']);w.writerows(summary)
    means={arm:np.mean([r[-4:] for r in summary if r[0]==arm],axis=0) for arm,*_ in arms}
    gate=means['block15'][1]>=1 and means['block25'][1]>=1 and means['scatter25'][2]>=3 and min(v[0] for v in means.values())>=-.5 and np.mean([v[3] for v in means.values()])>=.25
    print('MEANS',means,'GATE',gate,'runtime',time.monotonic()-start)
if __name__=='__main__':run()
