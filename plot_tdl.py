import csv,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader(open('tdl_evaluation/summary.csv')))
fig,axs=plt.subplots(2,2,figsize=(10,6))
methods=['independent_EM','old_hybrid','adaptive_iid','adaptive']
colors=['#a34936','#8370a7','#4286a5','#006e52']
arms=['clean','block4','scatter5','hetero4']; labels=['Clean','Contiguous 4','Scattered 5','Heterogeneous 4']
for j,snr in enumerate([10,20]):
  for i,(metric,lab) in enumerate([('nmse_','NMSE (dB)'),('ber_','Bit error rate (%)')]):
    ax=axs[i,j]
    for z,(m,c) in enumerate(zip(methods,colors)):
      vals=[]
      for arm in arms:
        ar=[float(r[metric+m]) for r in rows if int(r['snr'])==snr and r['arm']==arm]
        vals.append(np.mean(ar)*(100 if metric=='ber_' else 1))
      ax.bar(np.arange(4)+(z-1.5)*.18,vals,width=.17,label=m.replace('_',' '),color=c)
    ax.set_title(f'SNR {snr} dB');ax.set_xticks(np.arange(4),labels,rotation=10);ax.set_ylabel(lab);ax.grid(axis='y',alpha=.2)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,fontsize=9)
fig.tight_layout(rect=[0,.07,1,1]);fig.savefig('tdl_comparison.pdf');fig.savefig('tdl_comparison.png',dpi=220)
