import csv,json
import numpy as np
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('paired_comparator_errors.csv')))
physics=list(csv.DictReader(open('physics_residual_errors.csv')))
assert all((a['arm'],a['snr'],a['trial'])==(b['arm'],b['snr'],b['trial']) for a,b in zip(rows,physics))
for a,b in zip(rows,physics):a['physics_residual']=b['error']
methods=['adaptive','independent_EM','adaptive_iid','old_hybrid','qkd_cnn','mata_cnn','mlp','adomp_style','student_t','physics_residual']
groups=defaultdict(list)
for r in rows:groups[r['arm'],int(r['snr'])].append(r)
summ=[]; rng=np.random.default_rng(907199)
bootstrap=defaultdict(list)
for (arm,snr),a in groups.items():
 e=np.array([[float(r[m]) for m in methods] for r in a])
 den=sum(float(r['energy']) for r in a)
 nmse=10*np.log10(e.sum(0)/den)
 summ.append([arm,snr,*nmse])
 if arm!='clean':
  idx=rng.integers(len(a),size=(2000,len(a)))
  errs=e[idx].sum(1)
  for j,m in enumerate(methods[1:],start=1):bootstrap[m].append(10*np.log10(errs[:,j]/errs[:,0]))
with open('extended_comparator_summary.csv','w') as f:
 w=csv.writer(f);w.writerow(['arm','snr',*methods]);w.writerows(summ)
S=np.array([r[2:] for r in summ if r[0]!='clean'])
C=np.array([r[2:] for r in summ if r[0]=='clean'])
print('method, mean_nonclean_dB, gain_proposed_dB, CI_lo, CI_hi, clean_delta_proposed_dB, cells_proposed_better')
output=[]
for j,m in enumerate(methods):
  gain=(S[:,j]-S[:,0]).mean()
  ci=np.quantile(np.mean(bootstrap[m],axis=0),[.025,.975]) if j else [0,0]
  row=[m,S[:,j].mean(),gain,*ci,(C[:,j]-C[:,0]).mean(),int(np.count_nonzero(S[:,j]>S[:,0]))]
  output.append(row);print(*row,sep=',')
with open('aggregate_comparison.csv','w') as f:
 w=csv.writer(f);w.writerow(['method','mean_nonclean_nmse_db','proposed_gain_db','ci_low','ci_high','clean_gain_db','nonclean_cells_proposed_better']);w.writerows(output)
names={'adaptive':'Mixed-support proposal','independent_EM':'Independent EM','adaptive_iid':'IID prior ablation','old_hybrid':'Fixed hybrid','qkd_cnn':'Catak CNN adaptation','mata_cnn':'Mata CNN adaptation','mlp':'MLP','adomp_style':'Yu A-DOMP-style','student_t':'Student-t','physics_residual':'Physics residual MLP'}
fig,ax=plt.subplots(figsize=(10,5.5))
order=np.argsort([x[2] for x in output])
values=[output[i][2] for i in order]
err=[ [max(0,output[i][2]-output[i][3]) for i in order],[max(0,output[i][4]-output[i][2]) for i in order] ]
ax.barh(np.arange(len(order)),values,xerr=np.array(err),color=['#19754a' if output[i][0]=='adaptive' else '#507da2' for i in order],capsize=3)
ax.set_yticks(np.arange(len(order)),[names[output[i][0]] for i in order])
ax.axvline(0,color='black',lw=.8);ax.set_xlabel('Proposed NMSE improvement (dB); positive is better')
ax.set_title('Paired locked-test comparison: 21 non-clean cells')
ax.grid(axis='x',alpha=.2);fig.tight_layout()
fig.savefig('comparators_gain.pdf');fig.savefig('comparators_gain.png',dpi=220)
