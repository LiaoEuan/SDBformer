# Plot actual S01 test membership and fold scores from the audited trial and window splits.
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
out = root / 'report'
out.mkdir(exist_ok=True)
runs = pd.read_csv(out/'all_runs.csv')
fig = plt.figure(figsize=(11,6.7))
grid = fig.add_gridspec(3,2,width_ratios=[5,1.45],height_ratios=[.2,1,1],
                        top=.79,bottom=.14,left=.08,right=.97,hspace=.54,wspace=.09)
fig.text(.08,.92,'DTU S01   /   Where do the test windows come from?',fontsize=18,
         weight='bold',color='#172844')
fig.text(.08,.86,'Each row holds out 600 one-second windows. Each column represents one complete 50-second trial.',
         fontsize=11,color='#405776')
label_ax=fig.add_subplot(grid[0,0])
predictions = pd.read_csv(out / 'predictions_all.csv')
labels = predictions.groupby('trial').truth.first().sort_index().to_numpy()
label_ax.imshow(labels[None,:],aspect='auto',cmap=ListedColormap(['#aed1f1','#fac690']))
label_ax.set_axis_off()
for a,b in [(0,17),(17,40),(40,49),(49,60)]:
    label_ax.text((a+b-1)/2,0,f'Class {labels[a]}',ha='center',va='center',fontsize=9)
fig.text(.85,.795,'Test accuracy',fontsize=11,ha='center',color='#263955')
for row,protocol in enumerate(['trial','window'],1):
    ax = fig.add_subplot(grid[row,0])
    score_ax = fig.add_subplot(grid[row,1])
    matrix = np.zeros((5,3000),dtype=bool)
    for fold in range(1,6):
        ids = np.load(root/f'splits/{protocol}_{fold:02d}.npz')['test']
        matrix[fold-1,ids]=True
    assert np.all(matrix.sum(0)==1)
    # Each 50-second trial is drawn as 5 rows of 10 windows, ordered left-to-right.
    display=matrix.reshape(5,60,5,10).transpose(0,2,1,3).reshape(25,600)
    color = '#007974' if row==1 else '#7252a5'
    ax.imshow(display,cmap=ListedColormap(['#e6edf3',color]),interpolation='nearest',aspect='auto',
              extent=(.5,60.5,5.5,.5))
    for x in np.arange(.5,61):
        ax.axvline(x,color='white',lw=.55)
    for y in np.arange(.5,6):
        ax.axhline(y,color='white',lw=2)
    ax.set_yticks(range(1,6),[f'Fold {i}' for i in range(1,6)])
    ax.set_xticks([1,10,20,30,40,50,60])
    ax.tick_params(length=0,pad=4,labelsize=9)
    ax.set_title('Trial-wise  /  12 whole trials held out' if row==1 else 'Window-wise  /  test windows sampled across trials',
                 loc='left',fontsize=11,color=color,weight='bold',pad=8)
    subset=runs[(runs.protocol==protocol)&(runs.ratio_pct==100)].sort_values('fold')
    scores = subset.accuracy.to_numpy()*100
    score_ax.barh(range(1,6),scores,color=color,height=.6)
    for i,value in enumerate(scores,1):
        score_ax.text(value+2,i,f'{value:.2f}%',fontsize=9,va='center')
    score_ax.set(xlim=(0,106),ylim=(5.5,.5),xticks=[],yticks=[])
    score_ax.set_title(f'Mean  {scores.mean():.2f}%',fontsize=11,color=color,weight='bold',pad=8)
    for box in [ax,score_ax]:
        box.spines[:].set_visible(False)
fig.text(.08,.045,'Trial ID 1–60    /    Colored cells = test windows    /    Light gray = training windows',fontsize=10,color='#405776')
fig.savefig(out/'folds.png',dpi=200)
fig.savefig(out/'folds.pdf')
