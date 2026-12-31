# Rebuild S01 metrics from per-window predictions and audit all saved partitions and state dicts.
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import mne
import sklearn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold

from train import DE, ROOT, RATIOS, save_json
from models.within import Optimized_SNN_DE_DBformer
from models.loso import Ablation_SNN_Disentangled_DBformer

final = '--within' not in sys.argv
dest = ROOT / ('report' if final else 'within_report')
dest.mkdir(exist_ok=True)
with np.load(DE) as data:
    labels = data['labels']
    features = data['DE']
within_model = Optimized_SNN_DE_DBformer(66, 5, emb_size=48, depth=3, num_heads=8)
loso_model = Ablation_SNN_Disentangled_DBformer(66, 256, 16, 16, 17, 128, 3, 8)
records, predictions = [], []


def check_run(protocol, fold, ratio, test, train=None):
    folder = ROOT / f'results/{protocol}/fold_{fold:02d}/ratio_{ratio:03d}'
    meta = json.loads((folder / 'metrics.json').read_text())
    assert (meta['protocol'], meta['fold'], meta['ratio_pct']) == (protocol, fold, ratio)
    assert meta['seed'] == 3407+fold and meta['subject'] == 1
    hist = pd.read_csv(folder / 'train_history.csv')
    epochs = 50 if protocol == 'loso' else 60
    assert hist.epoch.tolist() == list(range(1, epochs+1))
    assert np.isfinite(hist.values).all() and hist.train_accuracy.between(0,1).all()
    params = torch.load(folder / 'model_final.pt', map_location='cpu', weights_only=True)
    assert all(torch.isfinite(t).all() for t in params.values())
    model = loso_model if protocol == 'loso' else within_model
    model.load_state_dict(params, strict=True)
    df = pd.read_csv(folder / 'predictions.csv')
    assert len(df) == len(test) == meta['n_test']
    assert np.array_equal(df.window_id.to_numpy(), test)
    assert np.array_equal(df.trial.to_numpy(), test//50 + 1)
    assert np.array_equal(df.truth.to_numpy(), labels[test])
    prob = df[['p0','p1']].to_numpy()
    assert np.allclose(prob.sum(1),1) and np.all((prob>=0) & (prob<=1))
    # CSV rounding may lose the last digit. Exact ties map to label 0.
    assert np.array_equal(prob.argmax(1), df.prediction.to_numpy())
    if train is not None:
        assert len(train) == meta['n_train'] and set(train).isdisjoint(test)
        with np.load(folder / 'csp.npz') as state:
            assert np.array_equal(state['train'],train) and np.array_equal(state['test'],test)
            assert state['filters'].shape == (66,66) and np.isfinite(state['filters']).all()
    else:
        assert meta['n_train'] == 17*2940
    for metric, value in [('accuracy',accuracy_score(df.truth,df.prediction)),
                          ('macro_f1',f1_score(df.truth,df.prediction,average='macro')),
                          ('kappa',cohen_kappa_score(df.truth,df.prediction))]:
        assert abs(meta[metric]-value)<1e-10
    records.append(meta)
    predictions.append(df.assign(protocol=protocol,fold=fold,ratio_pct=ratio))
    print('checked',protocol,fold,ratio,round(meta['accuracy'],5))


for protocol in ['trial','window']:
    y = labels[::50] if protocol=='trial' else labels
    splitter = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    for fold,(pool,held) in enumerate(splitter.split(y,y),1):
        split = np.load(ROOT / f'splits/{protocol}_{fold:02d}.npz')
        test = split['test']
        expected = np.arange(3000).reshape(60,50)[held].ravel() if protocol=='trial' else held
        assert np.array_equal(test,expected)
        previous = set()
        for ratio in (RATIOS + [100] if protocol=='trial' else [100]):
            train = split[f'train_{ratio}']
            assert previous < set(train) and len(train)==len(set(train))
            if protocol=='trial':
                assert set(train//50).isdisjoint(test//50)
                assert len(train)==round(48*ratio/100)*50
                assert (np.unique(train//50,return_counts=True)[1]==50).all()
            previous = set(train)
            check_run(protocol,fold,ratio,test,train)
        assert len(previous)==2400
        split.close()
if final:
    ids = json.loads((ROOT / 'splits/loso.json').read_text())
    assert ids['source_subjects']==list(range(2,19)) and ids['target_subject']==1
    check_run('loso',1,100,np.arange(3000).reshape(60,50)[:,:-1].ravel())

runs = pd.DataFrame(records)
assert len(runs) == (36 if final else 35)
runs.to_csv(dest / 'all_runs.csv',index=False)
pd.concat(predictions,ignore_index=True).to_csv(dest / 'predictions_all.csv',index=False)
summary = runs.groupby(['protocol','ratio_pct'],sort=False).agg(
    runs=('fold','count'),n_train=('n_train','first'),n_test=('n_test','first'),
    accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),
    macro_f1_mean=('macro_f1','mean'),kappa_mean=('kappa','mean')).reset_index()
summary.to_csv(dest / 'summary.csv',index=False)
print(summary.to_string(index=False))
files = [ROOT / f for f in ('train.py','run.sh','within_data.py','verify.py','models/within.py','models/loso.py')]
save_json(dest/'config.json',dict(server_root=str(ROOT),seed=42,subject=1,split='StratifiedKFold',
    training='AdamW lr=0.0001 wd=0.001, fixed epochs, final evaluation only',
    trial='1s DE 66x5, 66 CSP components fitted per training subset, 60 epochs, batch 128',
    window='same as trial, stratified split over individual 1 s windows',
    loso='2s EEG stride 1s per trial, channel min-max per window, all disentanglement losses, 50 epochs, batch 64',
    torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,mne=mne.__version__,
    sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    de_source=str(DE),de_sha256=hashlib.sha256(DE.read_bytes()).hexdigest()))
from plot_curve import build_report
build_report(dest)
print('VERIFIED', len(records), 'runs')
