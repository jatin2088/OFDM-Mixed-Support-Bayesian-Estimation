import csv, pathlib, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from adaptive_v2 import METHODS
D=pathlib.Path('adaptive_v2_confirmation')
data=list(csv.DictReader((D/'errors.csv').open()))
groups=collections.defaultdict(list)
for row in data:groups[row['arm'],int(row['snr'])].append(row)
summary=list(csv.DictReader((D/'summary.csv').open()))
rgn=np.random.default_rng(881019)
methods=['nominal_LMMSE','independent_EM','old_hybrid','adaptive_iid','adaptive_hard','adaptive']
reference=min(METHODS[:6]+METHODS[7:9],key=lambda m:np.mean([float(r[m]) for r in summary if r['arm']!='clean']))
bs_all=[]
for (arm,snr),rows in groups.items():
    arr=np.array([[float(r[m]) for m in methods+[reference]] for r in rows])
    n=len(arr)
    idx=rgn.integers(n,size=(2000,n))
    sam=arr[idx].sum(axis=1)
    bs=10*np.log10(sam[:,-1]/sam[:,methods.index('adaptive')])
    if arm!='clean':bs_all.append(bs)
ci=np.quantile(np.mean(bs_all,axis=0),[.025,.975])
print('BEST STATIC OLD',reference,'paired bootstrap 95%',ci)
exact=list(csv.DictReader((D/'exact_reference.csv').open()))
d=sum(float(r['difference_energy']) for r in exact); e=sum(float(r['exact_estimate_energy']) for r in exact)
print('EXACT AUDIT n',len(exact),'approx/exact error comparison dB',10*np.log10(sum(float(r['approx_error']) for r in exact)/sum(float(r['exact_error']) for r in exact)),'estimate diff relative dB',10*np.log10(d/e))
candidates=np.array([int(r['candidates']) for r in data])
print('CANDIDATES',candidates.mean(),candidates.min(),candidates.max(),'fraction',candidates.mean()/(3*65536))
arms=list(dict.fromkeys(r['arm'] for r in summary))
labels={'clean':'Clean','block15':'Block 15 dB','block25':'Block 25 dB','scatter25':'Scattered 3','scatter4_25':'Scattered 4','scatter6_18':'Scattered 6','hetero4':'Heterogeneous 4','shifted_pdp':'Shifted PDP'}
fig,axs=plt.subplots(2,4,figsize=(14,6))
draw=['nominal_LMMSE','independent_EM','old_hybrid','adaptive_iid','adaptive']
colors=['#888888','#c45433','#7b68a6','#4488bb','#006c52']
for ax,arm in zip(axs.ravel(),arms):
 rows=[r for r in summary if r['arm']==arm];rows.sort(key=lambda r:int(r['snr']))
 for m,c in zip(draw,colors):
  ax.plot([int(r['snr']) for r in rows],[float(r[m]) for r in rows],label=m.replace('_',' '),color=c,marker='o',linewidth=1.7)
 ax.set_title(labels[arm]);ax.set_xticks([0,10,20]);ax.set_xlabel('SNR (dB)');ax.grid(alpha=.2)
for ax in axs[:,0]:ax.set_ylabel('NMSE (dB), lower is better')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=5,fontsize=9)
fig.tight_layout(rect=[0,.08,1,1]);fig.savefig('adaptive_confirmation.png',dpi=210);fig.savefig('adaptive_confirmation.pdf')
# standardized-profile results
R=list(csv.DictReader(open('tdl_evaluation/summary.csv')))
print('TDL cells',len(R))
for arm in ['clean','block4','scatter5','hetero4']:
    a=[r for r in R if r['arm']==arm]
    print('TDL',arm, 'vs best old per-cell NMSE dB',np.mean([min(float(r['nmse_'+m]) for m in ['nominal_LMMSE','averaged_LMMSE','independent_EM','old_block','old_hybrid'])-float(r['nmse_adaptive']) for r in a]),'BER adaptive',np.mean([float(r['ber_adaptive']) for r in a]),'BER EM',np.mean([float(r['ber_independent_EM']) for r in a]),'BER old hybrid',np.mean([float(r['ber_old_hybrid']) for r in a]))
