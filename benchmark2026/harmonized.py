import sys, time, json,csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run as b
import adaptive_v2 as v
P,L,N=b.P,b.L,b.N
HERE=Path(__file__).resolve().parent
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
def generate(seed,n):
    b.rng=np.random.default_rng(seed)
    ys,hs,snrs,arms=[],[],[],[]
    for snr in (0,10,20):
        s2=10**(-snr/10)
        for arm,width,inr,scatter,shift in v.ARMS:
            h,y,mask,p=v.generate(arm,width,inr,scatter,shift,n,s2)
            ys.append(y);hs.append(h);snrs.append(np.full(n,snr));arms.extend([arm]*n)
    return np.concatenate(ys),np.concatenate(hs),np.concatenate(snrs),np.array(arms)
def complex_channels(z,s):
    z=np.asarray(z)
    return np.stack([np.arcsinh(z.real),np.arcsinh(z.imag),np.broadcast_to(s[:,None]/20,z.shape)],axis=1).astype(np.float32)
def targets(h):return np.stack([h.real,h.imag],axis=1).astype(np.float32)
def interp(y):
    # Circular linear interpolation between each pair of known complex pilots.
    a=np.arange(8)/8
    return (y[:,:,None]*(1-a)[None,None,:]+np.roll(y,-1,axis=1)[:,:,None]*a[None,None,:]).reshape(-1,N)
def matrix_features(y,s,kind):
    return complex_channels(interp(y) if kind=='mata_cnn' else y,s)
def taps_from_grid(z):
    x=torch.complex(z[:,0],z[:,1])
    d=torch.fft.ifft(x,dim=-1)[:,:L]
    return torch.stack((d.real,d.imag),dim=1)
class QKDCNN(nn.Module):
    # Adapt the published 48/16, kernel 9/5/5, SELU/Softplus architecture.
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(3,48,9,padding=4,padding_mode='circular'),nn.SELU(),
             nn.Conv1d(48,16,5,padding=2,padding_mode='circular'),nn.Softplus(),
             nn.Conv1d(16,2,5,padding=2,padding_mode='circular'))
    def forward(self,x):return taps_from_grid(self.net(x))
class MataCNN(nn.Module):
    # Full-grid linear interpolation plus residual 1D CNN, a declared adaptation.
    def __init__(self):
        super().__init__()
        self.head=nn.Conv1d(3,32,7,padding=3,padding_mode='circular')
        self.body=nn.Sequential(nn.Conv1d(32,32,5,padding=2,padding_mode='circular'),nn.GELU(),
                                nn.Conv1d(32,32,5,padding=2,padding_mode='circular'),nn.GELU())
        self.tail=nn.Conv1d(32,2,3,padding=1,padding_mode='circular')
    def forward(self,x):
        a=self.head(x)
        return taps_from_grid(torch.sinh(x[:,:2])+self.tail(a+self.body(a)))
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(3*P,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),
                               nn.Linear(128,64),nn.GELU(),nn.Linear(64,2*L))
    def forward(self,x):return self.net(x).view(-1,2,L)
def predict(m,X):
    m.eval()
    with torch.no_grad():
        z=torch.cat([m(torch.from_numpy(X[i:i+512])) for i in range(0,len(X),512)]).numpy()
    return z[:,0]+1j*z[:,1]
def fit(kind,modeltype,train,val):
    xt=matrix_features(train[0],train[2],kind);yt=targets(train[1])
    xv=matrix_features(val[0],val[2],kind)
    results=[]
    for seed in (901,907):
      torch.manual_seed(seed)
      model=modeltype()
      opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
      dl=DataLoader(TensorDataset(torch.from_numpy(xt),torch.from_numpy(yt)),batch_size=192,shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
      best=1e9;bad=0;history=[];best_state=None;start=time.monotonic()
      for epoch in range(30):
        model.train()
        for x,y in dl:
          opt.zero_grad(set_to_none=True);loss=(model(x)-y).square().mean();loss.backward()
          torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
          opt.step()
        pred=predict(model,xv)
        err=np.sum(np.abs(pred-val[1])**2)/np.sum(np.abs(val[1])**2)
        history.append(float(err))
        if err<best-1e-6:
          best=err;best_state={k:t.detach().clone() for k,t in model.state_dict().items()};bad=0
        else:
          bad+=1
          if bad>=6:break
        if (epoch+1)%5==0:print(kind,seed,epoch+1,round(10*np.log10(err),3),flush=True)
      model.load_state_dict(best_state)
      result={'model':kind,'seed':seed,'best_val_nmse_db':float(10*np.log10(best)),'epoch_count':len(history),
              'params':sum(t.numel() for t in model.parameters()),'train_seconds':time.monotonic()-start,'validation_history':history}
      results.append(result)
      torch.save(best_state,HERE/f'{kind}_{seed}.pt')
      print('SELECTABLE',result['model'],seed,result['best_val_nmse_db'],result['train_seconds'],flush=True)
    chosen=min(results,key=lambda r:r['best_val_nmse_db'])
    return chosen,results
def domp(y,snr,threshold):
    # Orthogonal Fourier columns: group selection and residual-energy drop are exact per tap.
    z=y@b.A.conj()/P
    s2=10.**(-snr/10.)
    drop=P*np.abs(z)**2
    return z*(drop>=threshold*s2[:,None]*np.log(L))
def student(y,snr,nu):
    s2=10.**(-snr/10.)
    h=np.empty((len(y),L),complex)
    for sn in (0,10,20):
      ix=snr==sn;Y=y[ix];s=10.**(-sn/10.)
      pred=b.linear(Y,np.full_like(Y.real,s));var=0.
      for _ in range(25):
        d=np.abs(Y-pred@b.A.T)**2+var
        w=(nu+1)/(nu*s+d)
        cov=np.linalg.inv(np.diag(1/b.pdp)[None,:,:]+np.einsum('pl,bp,pm->blm',b.A.conj(),w,b.A,optimize=True))
        pred=np.einsum('blm,bm->bl',cov,(Y*w)@b.A.conj())
        var=np.real(np.einsum('pl,blm,pm->bp',b.A,cov,b.A.conj(),optimize=True))
      h[ix]=pred
    return h
def score(z,h):return np.sum(np.abs(z-h)**2)/np.sum(np.abs(h)**2)
def main():
    t0=time.monotonic()
    train=generate(2026123001,800);val=generate(2026123002,160)
    chosen=[];traces=[]
    for name,typ in [('qkd_cnn',QKDCNN),('mata_cnn',MataCNN),('mlp',MLP)]:
      a,history=fit(name,typ,train,val);chosen.append(a);traces.extend(history)
    thr=min([.25,.5,1.,2.,4.],key=lambda q:score(domp(val[0],val[2],q),val[1]))
    nu=min([.25,.5,1.,2.,4.,8.],key=lambda q:score(student(val[0],val[2],q),val[1]))
    (HERE/'training_selection.json').write_text(json.dumps({'chosen':chosen,'all_runs':traces,'domp_threshold':thr,'student_nu':nu},indent=2))
    y,h,snr,arms=generate(95528471,400)
    old=list(csv.DictReader(open(HERE.parent/'adaptive_v2_confirmation/errors.csv')))
    energies=np.sum(np.abs(h)**2,axis=1)
    assert len(old)==len(h)==9600
    assert np.allclose(energies,np.array([float(r['energy']) for r in old]),rtol=1e-12,atol=1e-12)
    assert all(r['arm']==arm and int(r['snr'])==s for r,arm,s in zip(old,arms,snr))
    est=[];names=[]
    for r,(name,typ) in zip(chosen,[('qkd_cnn',QKDCNN),('mata_cnn',MataCNN),('mlp',MLP)]):
      model=typ();model.load_state_dict(torch.load(HERE/f"{name}_{r['seed']}.pt",weights_only=True))
      z=predict(model,matrix_features(y,snr,name));est.append(z);names.append(name)
    est.extend([domp(y,snr,thr),student(y,snr,nu)]);names+=['adomp_style','student_t']
    errs=np.stack([np.sum(np.abs(z-h)**2,axis=1) for z in est],axis=1)
    allnames=['adaptive','independent_EM','adaptive_iid','old_hybrid',*names]
    previous=np.array([[float(r[m]) for m in allnames[:4]] for r in old])
    E=np.concatenate((previous,errs),axis=1)
    with open(HERE/'paired_comparator_errors.csv','w') as f:
       w=csv.writer(f);w.writerow(['arm','snr','trial','energy',*allnames])
       for i in range(len(h)):w.writerow([arms[i],snr[i],old[i]['trial'],energies[i],*E[i]])
    summ=[]
    for s in (0,10,20):
      for arm,*_ in v.ARMS:
        ix=(arms==arm)&(snr==s)
        db=10*np.log10(E[ix].sum(0)/energies[ix].sum())
        summ.append([arm,s,*db])
    with open(HERE/'comparator_summary.csv','w') as f:
       w=csv.writer(f);w.writerow(['arm','snr',*allnames]);w.writerows(summ)
    for j,name in enumerate(allnames):
       nonclean=[r for r in summ if r[0]!='clean'];gain=np.mean([r[j+2]-r[2] for r in nonclean])
       print('NONCLEAN GAIN vs',name,round(gain,4),flush=True)
    print('TOTAL RUNTIME',time.monotonic()-t0,flush=True)
if __name__=='__main__':main()
