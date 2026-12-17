"""Optional dependency: matplotlib. Render the published CPU figures from CSV."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1] / 'results/cpu'

def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

def draw(x,y,labels,xname,yname,name):
    ink='#0c2134'
    fig,ax=plt.subplots(figsize=(8,4.8),facecolor='#F6F7F2')
    ax.set_facecolor('#F6F7F2')
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#ccd9d9')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,labelsize=12,colors=ink,pad=8)
    ax.plot(x,y,lw=3,marker='o',ms=10,color='#007568')
    ax.set_ylim(0,max(y)*1.20)
    if name=='recall':
        ax.set_yticks(range(0,101,20))
    ax.margins(x=.13)
    ax.set_xlabel(xname,fontsize=14,labelpad=10,color=ink)
    ax.set_ylabel(yname,fontsize=14,labelpad=8,color=ink)
    if name=='scaling':
        ax.set_xticks(x)
    for a,b,label in zip(x,y,labels):
        ax.annotate(label,(a,b),xytext=(0,13),textcoords='offset points',
                    ha='center',color=ink,fontsize=13,weight='bold')
    fig.tight_layout()
    fig.savefig(root/(name+'.png'),dpi=180)

if __name__=='__main__':
    data=read('summary.csv')[1:]
    speed=[float(data[0]['median_s'])/float(r['median_s']) for r in data]
    draw([int(r['routers']) for r in data],speed,[f'{v:.2f}×'.replace('.',',') for v in speed],
         'Потоки на каждой стадии при 4 читателях','Ускорение относительно B','scaling')
    rec=read('retrieval.csv')
    draw([float(r['p50_ms']) for r in rec],[100*float(r['recall']) for r in rec],
         ['nprobe = '+r['nprobe'] for r in rec],'Медиана времени поиска, мс','Recall@10, %','recall')
