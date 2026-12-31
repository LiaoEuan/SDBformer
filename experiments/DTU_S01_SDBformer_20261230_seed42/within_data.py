# Generate the two fixed S01 splits. Fit CSP only on the selected training subset.
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from mne.decoding import CSP
from sklearn.model_selection import StratifiedKFold

from train import DE, RATIOS, ROOT, save_json


def make_splits():
    with np.load(DE) as data:
        y = data['labels']
        x = data['DE']
    assert x.shape == (3000, 66, 5) and np.isfinite(x).all()
    groups = np.arange(len(y)).reshape(60, 50)
    trial_labels = y[groups[:, 0]]
    assert np.all(y[groups] == trial_labels[:, None])
    rows = []
    splitter = StratifiedKFold(5, shuffle=True, random_state=42)
    for protocol, labels in [('trial', trial_labels), ('window', y)]:
        tested = []
        for fold, (train, test) in enumerate(splitter.split(labels, labels), 1):
            held = groups[test].ravel() if protocol == 'trial' else test
            tested.extend(held)
            assert len(held) == 600 and len(np.unique(y[held])) == 2
            split = dict(test=held)
            if protocol == 'trial':
                rng = np.random.default_rng([42, 1, fold])
                by_class = [rng.permutation(train[labels[train] == k]) for k in [0, 1]]
                split['train_100'] = groups[train].ravel()
                for ratio in RATIOS:
                    size = round(48 * ratio / 100)
                    n1 = round(size * len(by_class[1]) / 48)
                    subset = np.r_[by_class[0][:size-n1], by_class[1][:n1]]
                    split[f'train_{ratio}'] = groups[np.sort(subset)].ravel()
            else:
                split['train_100'] = train
            previous = set()
            for ratio in (RATIOS + [100] if protocol == 'trial' else [100]):
                selected = split[f'train_{ratio}']
                assert previous < set(selected) and set(selected).isdisjoint(held)
                if protocol == 'trial':
                    assert set(selected//50).isdisjoint(held//50)
                    assert len(selected) == round(48*ratio/100)*50
                previous = set(selected)
                rows.append(dict(protocol=protocol, fold=fold, ratio_pct=ratio,
                                 n_train=len(selected), n_test=len(held),
                                 train_class1=int(y[selected].sum()), test_class1=int(y[held].sum())))
            assert len(previous) == 2400
            np.savez(ROOT / f'splits/{protocol}_{fold:02d}.npz', **split)
        assert sorted(tested) == list(range(3000))
    pd.DataFrame(rows).to_csv(ROOT / 'splits/summary.csv', index=False)
    save_json(ROOT / 'splits/loso.json', dict(source_subjects=list(range(2, 19)), target_subject=1,
              window_s=2, stride_s=1, trial_s=50, windows_per_trial=49, normalization='per 2s channel min-max'))
    print('Ready:', len(rows), 'within-subject fits')


def load_fold(protocol, fold, ratio, out):
    mne.set_log_level('ERROR')
    with np.load(ROOT / f'splits/{protocol}_{fold:02d}.npz') as split:
        train, test = split[f'train_{ratio}'], split['test']
    with np.load(DE) as data:
        x, y = data['DE'][train], data['labels'][train]
    csp = CSP(n_components=66, reg=None, log=None, cov_est='concat',
              transform_into='csp_space', norm_trace=True)
    transformed = csp.fit_transform(x, y)
    assert transformed.shape == (len(train), 66, 5) and np.isfinite(transformed).all()
    np.savez(out / 'csp.npz', filters=csp.filters_, train=train, test=test)
    return torch.from_numpy(transformed).float().cuda(), torch.from_numpy(y).long().cuda(), test, csp


if __name__ == '__main__':
    make_splits()
