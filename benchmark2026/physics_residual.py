"""Strong comparator: residual neural regression with robust EM initial channel estimate."""
import time,csv,json
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
import harmonized as q
from pathlib import Path
HERE=Path(__file__).resolve().parent
torch.set_num_threads(3)
def inputs(y,snr):
    # Same pilot observations and thermal SNR. EM gives a physics-informed starting estimate.
    h0=np.empty((len(y),q.L),complex)
    for s in (0,10,20):
        ix=snr==s
        h0[ix]=q.b.independent_em(y[ix],10.**(-s/10))
    resid=y-h0@q.b.A.T
    X=np.concatenate([np.arcsinh(y.real),np.arcsinh(y.imag),np.arcsinh(resid.real),
                      np.arcsinh(resid.imag),h0.real,h0.imag,snr[:,None]/20],axis=1)
    return X.astype(np.float32),q.targets(h0)
class Model(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,160),nn.GELU(),nn.Linear(160,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,16))
    def forward(self,x,h0):return h0+self.net(x).reshape(-1,2,8)
def predict(m,x,h):
    with torch.no_grad():
      m.eval()
      z=torch.cat([m(torch.from_numpy(x[i:i+512]),torch.from_numpy(h[i:i+512])) for i in range(0,len(x),512)]).numpy()
    return z[:,0]+1j*z[:,1]
def main():
    train=q.generate(2026123001,800);val=q.generate(2026123002,160)
    xt,ht=inputs(train[0],train[2]); xv,hv=inputs(val[0],val[2])
    yt=q.targets(train[1]);weights=np.array([1+0 if s==0 else 3 if s==10 else 10 for s in train[2]],np.float32)
    # Predeclared SNR-balanced loss: fixed weights, no final-test selection.
    trials=[];states=[]
    for seed in (901,907):
      torch.manual_seed(seed)
      m=Model(xt.shape[1]);opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=1e-5)
      best=float('inf');bad=0;best_state=None;history=[];t=time.monotonic()
      dl=DataLoader(TensorDataset(torch.from_numpy(xt),torch.from_numpy(ht),torch.from_numpy(yt),torch.from_numpy(weights)),batch_size=192,shuffle=True,generator=torch.Generator().manual_seed(seed))
      for epoch in range(35):
        m.train()
        for x,h0,y,w in dl:
          opt.zero_grad(set_to_none=True);d=(m(x,h0)-y).square().mean((1,2))
          loss=(w*d).mean(); loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        z=predict(m,xv,hv)
        # Validation criterion average across all stress/SNR cells, matching comparative reporting.
        cell=[]
        for s in (0,10,20):
          for arm,*_ in q.v.ARMS:
            ix=(val[2]==s)&(val[3]==arm);cell.append(10*np.log10(q.score(z[ix],val[1][ix])))
        loss=float(np.mean(cell));history.append(loss)
        if loss<best-1e-4:
          best=loss;best_state={k:v.detach().clone() for k,v in m.state_dict().items()};bad=0
        else:
          bad+=1
          if bad>=7:break
      print('physics residual',seed,best,'secs',time.monotonic()-t,flush=True)
      trials.append({'seed':seed,'val_mean_cell_db':best,'history':history,'seconds':time.monotonic()-t,'params':sum(p.numel() for p in m.parameters())});states.append(best_state)
    ix=min(range(len(trials)),key=lambda i:trials[i]['val_mean_cell_db'])
    m=Model(xt.shape[1]);m.load_state_dict(states[ix]);torch.save(states[ix],HERE/'physics_residual.pt')
    (HERE/'physics_residual_selection.json').write_text(json.dumps({'chosen':trials[ix],'runs':trials},indent=2))
    y,h,snr,arms=q.generate(95528471,400)
    x0,h0=inputs(y,snr)
    z=predict(m,x0,h0)
    old=list(csv.DictReader(open(HERE.parent/'adaptive_v2_confirmation/errors.csv')))
    den=np.sum(np.abs(h)**2,axis=1);e=np.sum(np.abs(z-h)**2,axis=1)
    assert np.allclose(den,[float(r['energy']) for r in old],rtol=1e-12,atol=1e-12)
    summ=[]
    for s in (0,10,20):
      for arm,*_ in q.v.ARMS:
        j=(snr==s)&(arms==arm)
        a=np.array([float(r['adaptive']) for r in old])[j]
        db=10*np.log10(e[j].sum()/den[j].sum())
        gain=10*np.log10(e[j].sum()/a.sum())
        summ.append([arm,s,db,gain])
    with open(HERE/'physics_residual_summary.csv','w') as f:
      w=csv.writer(f);w.writerow(['arm','snr','nmse_db','adaptive_gain_db']);w.writerows(summ)
    with open(HERE/'physics_residual_errors.csv','w') as f:
      w=csv.writer(f);w.writerow(['arm','snr','trial','energy','error'])
      for i in range(len(h)):w.writerow([arms[i],snr[i],old[i]['trial'],den[i],e[i]])
    print('average against physics residual',np.mean([r[-1] for r in summ if r[0]!='clean']))
if __name__=='__main__':main()
