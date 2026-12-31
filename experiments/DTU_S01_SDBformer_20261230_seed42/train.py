# DTU S01. Train one LOSO target or one within-subject fold, save final weights and predictions.
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.nn.functional import cross_entropy

from plot_curve import RATIOS

ROOT = Path(__file__).resolve().parent
EEG = Path(os.environ.get('DTU_EEG', ROOT / 'data/EEG'))
DE = Path(os.environ.get('DTU_DE', ROOT / 'data/S1_DE_Features_1s.npz'))
SUBJECT = 1


def save_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def read_subject(subject):
    # Join adjacent 1 s slices inside the same 50 s event, stride 1 s.
    with np.load(EEG / f'S{subject}_Dataset_1s.npz', allow_pickle=True) as data:
        events = data['event_slices'][:, 0]
        starts = [i for i in range(1, len(events)) if events[i] is not events[i-1]]
        assert starts == list(range(50, 3000, 50))
        labels = np.array([int(x.item().item()) - 1 for x in events[::50]])
        assert set(labels) == {0, 1}
        x = torch.from_numpy(data['eeg_slices'].astype(np.float32))
    assert x.shape == (3000, 66, 128) and torch.isfinite(x).all()
    x = x.reshape(60, 50, 66, 128)
    x = torch.cat((x[:, :-1], x[:, 1:]), dim=-1).reshape(-1, 66, 256)
    # Same min/max convention as the public 2 s input loader.
    low = x.amin(-1, keepdim=True)
    x.sub_(low).div_(x.amax(-1, keepdim=True) + 1e-8)
    return x, torch.from_numpy(np.repeat(labels, 49))


def loso_data():
    subjects = [s for s in range(1, 19) if s != SUBJECT]
    x = torch.empty((len(subjects)*2940, 66, 256), device='cuda')
    y = torch.empty(len(x), device='cuda', dtype=torch.long)
    domains = torch.arange(len(subjects), device='cuda').repeat_interleave(2940)
    for domain, subject in enumerate(subjects):
        eeg, labels = read_subject(subject)
        start = domain * 2940
        x[start:start+2940].copy_(eeg)
        y[start:start+2940].copy_(labels)
    return x, y, domains


def fit(model, x, y, domains, epochs, batch):
    # Fixed epochs. No evaluation on the held-out set inside this loop.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3,
                                  fused=True, capturable=True)
    model.train()
    alpha = torch.zeros((), device='cuda')
    totals = torch.zeros(2, device='cuda')
    indices = torch.empty(batch, device='cuda', dtype=torch.long)
    steps = (len(y)+batch-1)//batch

    def update(ids):
        optimizer.zero_grad(set_to_none=True)
        labels = y[ids]
        if domains is None:
            logits = model(x[ids])
            loss = cross_entropy(logits, labels)
        else:
            logits, adv, spec, task_features, subject_features = model(x[ids], alpha)
            loss = (cross_entropy(logits, labels) + cross_entropy(adv, domains[ids])
                    + cross_entropy(spec, domains[ids])
                    + 0.1 * calc_orthogonal_loss(task_features, subject_features))
        loss.backward()
        optimizer.step()
        totals[0].add_(loss.detach() * len(ids))
        totals[1].add_((logits.detach().argmax(1) == labels).sum())

    # Capture the repeated full batch on a side stream. Tail batches run eagerly.
    graph = None
    history = []
    for epoch in range(epochs):
        totals.zero_()
        order = torch.randperm(len(y), device='cuda')
        for step, ids in enumerate(order.split(batch)):
            number = epoch * steps + step
            if domains is not None:
                alpha.fill_(2.0 / (1.0 + np.exp(-10.0 * number / (epochs * steps))) - 1.0)
            if len(ids) < batch or number < 4 or os.getenv('EAGER'):
                update(ids)
                continue
            indices.copy_(ids)
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    update(indices)
            graph.replay()
        loss, acc = (totals / len(y)).tolist()
        if not np.isfinite(loss):
            raise FloatingPointError(f'Invalid training loss at epoch {epoch+1}')
        history.append(dict(epoch=epoch+1, train_loss=loss, train_accuracy=acc))
        if epoch == 0 or (epoch+1) % 5 == 0:
            print(time.strftime('%T'), epoch+1, 'loss', round(loss, 5), 'train_acc', round(acc, 5))
    return pd.DataFrame(history)


def train_one(protocol, fold, ratio):
    out = ROOT / 'results' / protocol / f'fold_{fold:02d}' / f'ratio_{ratio:03d}'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'metrics.json').exists():
        print('Already complete', out)
        return
    start = time.monotonic()
    seed = 3407 + fold
    torch.manual_seed(seed)
    print(time.strftime('%T'), protocol, fold, ratio)
    if protocol == 'loso':
        epochs, batch = 50, 64
        x, y, domains = loso_data()
        model = Ablation_SNN_Disentangled_DBformer(
            66, 256, 16, 16, 17, emb_size=128, depth=3, num_heads=8).cuda()
    else:
        from within_data import load_fold
        epochs, batch = 60, 128
        x, y, test, csp = load_fold(protocol, fold, ratio, out)
        domains = None
        model = Optimized_SNN_DE_DBformer(66, 5, emb_size=48, depth=3, num_heads=8).cuda()
    print('Training', tuple(x.shape), 'parameters', sum(p.numel() for p in model.parameters()))
    history = fit(model, x, y, domains, epochs, batch)
    history.to_csv(out / 'train_history.csv', index=False)
    torch.save(model.state_dict(), out / 'model_final.pt')
    model.eval()
    if protocol == 'loso':
        held, labels = read_subject(SUBJECT)
        truth = labels.numpy()
        test = np.arange(3000).reshape(60, 50)[:, :-1].ravel()
    else:
        with np.load(DE) as data:
            held = torch.from_numpy(csp.transform(data['DE'][test])).float()
            truth = data['labels'][test]
    with torch.inference_mode():
        scores = []
        for part in held.split(batch):
            output = model(part.cuda())
            logits = output[0] if protocol == 'loso' else output
            scores.append(logits.softmax(1).cpu())
        prob = torch.cat(scores).numpy()
    assert np.isfinite(prob).all() and prob.shape == (len(truth), 2)
    pred = prob.argmax(axis=1)
    pd.DataFrame(dict(window_id=test, trial=test//50+1, second=test%50, truth=truth,
                      prediction=pred, p0=prob[:, 0], p1=prob[:, 1])).to_csv(out / 'predictions.csv', index=False)
    metrics = dict(subject=SUBJECT, protocol=protocol, fold=fold, ratio_pct=ratio, seed=seed,
                   n_train=len(y), n_test=len(truth), epochs=epochs, batch=batch,
                   accuracy=accuracy_score(truth, pred), macro_f1=f1_score(truth, pred, average='macro'),
                   kappa=cohen_kappa_score(truth, pred), job=os.environ['SLURM_JOB_ID'],
                   device=torch.cuda.get_device_name(), seconds=round(time.monotonic()-start, 2))
    save_json(out / 'metrics.json', metrics)
    print('FINISHED', metrics)


if __name__ == '__main__':
    assert torch.cuda.is_available()
    print('GPU', torch.cuda.get_device_name(), torch.__version__, os.uname().nodename)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    mode = sys.argv[1]
    if mode not in ('loso', 'trial', 'window', 'curve'):
        raise SystemExit('Choose loso, trial, window or curve')
    protocol = 'trial' if mode == 'curve' else mode
    fold = int(os.environ.get('SLURM_ARRAY_TASK_ID', 1))
    if protocol == 'loso':
        from models.loso import Ablation_SNN_Disentangled_DBformer, calc_orthogonal_loss
        assert fold == 1
    else:
        from models.within import Optimized_SNN_DE_DBformer
        assert protocol in ('trial', 'window') and 1 <= fold <= 5
    with torch.cuda.stream(torch.cuda.Stream()):
        for ratio in (RATIOS if mode == 'curve' else [100]):
            train_one(protocol, fold, ratio)
