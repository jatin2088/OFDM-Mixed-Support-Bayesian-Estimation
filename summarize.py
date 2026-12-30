import csv, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path
groups=defaultdict(list)
with open('hybrid_evaluation/summary.csv') as f:
 for r in csv.DictReader(f):groups[r['arm']].append(r)
arms=list(groups)
labels=['Clean','Block 15 dB','Block 25 dB','Scattered 3','Shifted PDP','Scattered 4']
methods=['independent_EM','soft_interval','hybrid_hard','hybrid_soft']
display=['Independent robust EM','Block-only mean','Hybrid hard MAP','Hybrid posterior mean']
colors=['#666666','#b24a3e','#5689a8','#146846']
fig,axs=plt.subplots(2,3,figsize=(11,6),sharex=True)
for ax,arm,label in zip(axs.ravel(),arms,labels):
 rows=groups[arm]
 for m,d,c in zip(methods,display,colors):
  ax.plot([int(r['snr']) for r in rows],[float(r[m]) for r in rows],marker='o',linewidth=1.8,label=d,color=c)
 ax.set_title(label)
 ax.set_xticks([0,10,20]);ax.grid(alpha=.2);ax.set_xlabel('SNR (dB)')
for ax in axs[:,0]:ax.set_ylabel('NMSE (dB), lower is better')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=9)
fig.tight_layout(rect=[0,.1,1,1])
fig.savefig('hybrid_nmse.pdf');fig.savefig('hybrid_nmse.png',dpi=220)
