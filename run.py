import numpy as np, csv, time, sys
from scipy.special import softmax
from pathlib import Path
N,P,L=128,16,8
A=np.exp(-2j*np.pi*np.arange(P)[:,None]*N/P*np.arange(L)[None,:]/N)
pdp=np.exp(-np.arange(L)/1.8); pdp/=pdp.sum()
C=np.diag(pdp)
masks=[np.zeros(P)]
for width in range(1,6):
    for start in range(P-width+1):
        for power in (10.,100.,1000.):
            m=np.zeros(P); m[start:start+width]=power; masks.append(m)
masks=np.array(masks)
prior=np.full(len(masks),.6/(len(masks)-1)); prior[0]=.4
rng=None

def cn(shape):
    return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)

def linear(y, noise):
    # hhat = C A^H (A C A^H + diag(noise))^-1 y
    s=A@C@A.conj().T + np.eye(P)*noise[...,None,:]
    v=np.linalg.solve(s,y[...,None])[...,0]
    return v @ (C@A.conj().T).T

def independent_em(y,s2):
    # Approximate posterior with independently corrupted pilot mixture.
    h=linear(y,np.full_like(y.real,s2))
    p=.15
    for _ in range(15):
        r=y-h@A.T
        # EM with posterior uncertainty, avoiding overconfidence from fitted residuals
        d=np.abs(r)**2
        if _>0:
            d+=predvar
        loggood=np.log(1-p)-np.log(s2)-d/s2
        logbad=np.log(p)-np.log(101*s2)-d/(101*s2)
        prob=1/(1+np.exp(np.clip(loggood-logbad,-700,700)))
        weight=(1-prob)/s2+prob/(101*s2)
        cov=np.linalg.inv(np.diag(1/pdp)[None,:,:]+np.einsum('pl,bp,pm->blm',A.conj(),weight,A,optimize=True))
        h=np.einsum('blm,bm->bl',cov,(y*weight)@A.conj())
        predvar=np.real(np.einsum('pl,blm,pm->bp',A,cov,A.conj(),optimize=True))
    return h

def mixture(y,s2):
    covariance=(A@C@A.conj().T)[None,:,:]+np.eye(P)[None,:,:]*(s2*(1+masks))[:,None,:]
    inv=np.linalg.inv(covariance)
    logdet=np.linalg.slogdet(covariance)[1]
    # likelihood and conditional posterior mean for every latent block/power
    v=np.einsum('kij,bj->bki',inv,y,optimize=True)
    q=np.real(np.einsum('bi,bki->bk',y.conj(),v,optimize=True))
    score=np.log(prior)[None,:]-logdet[None,:]-q
    post=softmax(score,axis=1)
    hh=np.einsum('li,bki->bkl',C@A.conj().T,v,optimize=True)
    soft=np.einsum('bk,bkl->bl',post,hh,optimize=True)
    hard=hh[np.arange(len(y)),score.argmax(1)]
    return soft,hard

ARMS=[('clean',0,0,False,False),('block15',3,15,False,False),('block25',5,25,False,False),('scatter25',3,25,True,False),('shifted_pdp',3,15,False,True)]
METHODS=['LS','nominal_LMMSE','averaged_LMMSE','independent_EM','hard_MAP','soft_interval','oracle']
def experiment(seed,trials):
    global rng
    rng=np.random.default_rng(seed); output=[]
    for arm,width,inr,scatter,shift in ARMS:
      for snr in (0,10,20):
        s2=10**(-snr/10)
        p=np.exp(-np.arange(L)/(4.0 if shift else 1.8)); p/=p.sum()
        h=cn((trials,L))*np.sqrt(p)
        mask=np.zeros((trials,P))
        if width:
          for j in range(trials):
            if scatter: idx=rng.choice(P,width,replace=False)
            else:
              start=rng.integers(P-width+1); idx=np.arange(start,start+width)
            mask[j,idx]=10**(inr/10)
        y=h@A.T+cn((trials,P))*np.sqrt(s2*(1+mask))
        soft,hard=mixture(y,s2)
        ls=y@A.conj()/P
        nominal=linear(y,np.full_like(y.real,s2))
        avg=linear(y,np.full_like(y.real,s2*(1+.15*100)))
        em=independent_em(y,s2)
        oracle=linear(y,s2*(1+mask))
        est=[ls,nominal,avg,em,hard,soft,oracle]
        denominator=np.sum(np.abs(h)**2,axis=1)
        errs=np.stack([np.sum(np.abs(x-h)**2,axis=1) for x in est],axis=1)
        for i in range(trials):
          output.append([arm,snr,i,denominator[i],*errs[i]])
    return output
def write_results(rows,name):
    path=Path(name); path.mkdir(exist_ok=True)
    with (path/'paired_errors.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['arm','snr','trial','energy',*METHODS]);w.writerows(rows)
    summary=[]
    for arm,*_ in ARMS:
      for snr in (0,10,20):
        a=np.array([r[3:] for r in rows if r[0]==arm and r[1]==snr])
        db=10*np.log10(a[:,1:].sum(0)/a[:,0].sum())
        # Strongest non-oracle competitor, incl hard interval selection.
        best=min(range(5),key=lambda i:db[i])
        summary.append((arm,snr,*db,METHODS[best],db[best]-db[5]))
    with (path/'summary.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['arm','snr',*METHODS,'best_baseline','soft_gain_db']);w.writerows(summary)
    gains={arm:np.mean([r[-1] for r in summary if r[0]==arm]) for arm,*_ in ARMS}
    gate=gains['clean']>=-.5 and gains['block15']>=1 and gains['block25']>=1 and gains['scatter25']>=-.5 and gains['shifted_pdp']>=-.5
    print(name,gains,'PASS' if gate else 'NO-GO',flush=True)
    return gate
if __name__=='__main__':
    start=time.monotonic()
    ok=write_results(experiment(4032,450),'development')
    if ok: write_results(experiment(29708,1500),'confirmation')
    print('Runtime',time.monotonic()-start)
