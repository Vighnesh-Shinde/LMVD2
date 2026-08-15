"""Fold training loop for GatedAVFormer."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.dataset import LMVDFold, Normalizer
from ..models.model import GatedAVFormer, ModelConfig
from .metrics import (confusion, participant_macro_f1, participant_metrics,
                      sample_metrics)


class TrainConfig:
    def __init__(self, **kw):
        self.epochs = 30               # matched to observed convergence (~ep14)
        self.batch_size = 16
        self.lr = 3e-4
        self.weight_decay = 0.05
        self.label_smoothing = 0.1     # small-data regularisation
        self.warmup_frac = 0.1
        self.grad_clip = 1.0
        self.patience = 15
        self.aux_weight = 0.3          # weight on each unimodal auxiliary loss
        self.ema_decay = 0.999         # eval on EMA weights; 0 disables
        self.num_workers = 2
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.__dict__.update(kw)

    def to_dict(self):
        return dict(self.__dict__)


class EMA:
    """Exponential moving average of weights, with warmup-adaptive decay.

    A fixed decay of 0.999 needs ~1000 steps to forget the random init, which at
    ~100 steps/epoch wastes the first 10 epochs. Ramping the decay in as
    (1+step)/(10+step) makes the average track closely from step one and relax to
    the target decay once enough history exists.
    """

    def __init__(self, model, decay: float):
        self.decay = decay
        self.step = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for s, p in zip(self.shadow.state_dict().values(),
                        model.state_dict().values()):
            if s.dtype.is_floating_point:
                s.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                s.copy_(p)

    @property
    def module(self):
        return self.shadow


def _loader(ds, bs, shuffle, workers):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers,
                      pin_memory=False, drop_last=False,
                      persistent_workers=workers > 0)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, labels, idxs, gates_a, gates_v = [], [], [], [], []
    for v, a, vl, al, y, j in loader:
        logits, aux = model(v.to(device), a.to(device), vl.to(device), al.to(device))
        probs.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
        labels.append(y.numpy())
        idxs.append(j.numpy())
        gates_a.append(aux["gate_audio"].cpu().numpy())
        gates_v.append(aux["gate_visual"].cpu().numpy())
    ga, gv = np.concatenate(gates_a), np.concatenate(gates_v)
    # std ACROSS samples: if this is ~0 the gate is constant and doing no work,
    # regardless of what its mean value happens to be.
    gate_stats = {"a_mean": float(ga.mean()), "v_mean": float(gv.mean()),
                  "a_std": float(ga.std()), "v_std": float(gv.std())}
    return (np.concatenate(probs), np.concatenate(labels), np.concatenate(idxs),
            gate_stats)


def train_fold(arrays, train_idx, val_idx, groups, fold, mcfg: ModelConfig,
               tcfg: TrainConfig, log=print, seed: int = 0):
    """Train one fold. Checkpoint selection is by participant-level macro F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(tcfg.device)
    norm = Normalizer(arrays, train_idx)

    tr_ds = LMVDFold(arrays, train_idx, norm, train=True)
    va_ds = LMVDFold(arrays, val_idx, norm, train=False)
    tr_ld = _loader(tr_ds, tcfg.batch_size, True, tcfg.num_workers)
    va_ld = _loader(va_ds, tcfg.batch_size * 2, False, tcfg.num_workers)

    model = GatedAVFormer(mcfg).to(device)

    # class weights from the TRAIN fold only
    y_tr = arrays.labels[train_idx]
    w = torch.tensor([len(y_tr) / (2 * max((y_tr == 0).sum(), 1)),
                      len(y_tr) / (2 * max((y_tr == 1).sum(), 1))],
                     dtype=torch.float, device=device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=tcfg.label_smoothing)

    decay = [p for n, p in model.named_parameters()
             if p.requires_grad and p.dim() > 1]
    no_decay = [p for n, p in model.named_parameters()
                if p.requires_grad and p.dim() <= 1]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tcfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=tcfg.lr)

    steps = max(len(tr_ld) * tcfg.epochs, 1)
    warm = max(int(steps * tcfg.warmup_frac), 1)

    def lr_at(s):
        if s < warm:
            return s / warm
        p = (s - warm) / max(steps - warm, 1)
        return 0.5 * (1 + np.cos(np.pi * min(p, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    # EMA of the weights. Validation folds are ~180 samples, so epoch-to-epoch
    # val scores are noisy and picking a single best raw epoch partly selects
    # noise; the averaged weights are markedly steadier.
    ema = EMA(model, tcfg.ema_decay) if tcfg.ema_decay > 0 else None

    best = {"participant_f1_macro": -1.0}
    best_state, bad, step = None, 0, 0

    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        t0, tot, seen = time.time(), 0.0, 0
        for v, a, vl, al, y, _ in tr_ld:
            v, a = v.to(device), a.to(device)
            vl, al, y = vl.to(device), al.to(device), y.to(device)
            logits, aux = model(v, a, vl, al)
            loss = crit(logits, y)
            if "logits_visual" in aux:
                loss = loss + tcfg.aux_weight * (crit(aux["logits_visual"], y)
                                                 + crit(aux["logits_audio"], y))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            step += 1
            tot += loss.item() * y.size(0)
            seen += y.size(0)

        eval_model = ema.module if ema is not None else model
        prob, ytrue, vidx, gates = evaluate(eval_model, va_ld, device)
        pred = (prob >= 0.5).astype(int)
        sm = sample_metrics(ytrue, pred)
        pm = participant_metrics(ytrue, prob, groups[vidx])
        sel = pm["participant_f1_macro"]

        log(f"    [f{fold}] ep{epoch:3d}  loss {tot/max(seen,1):.4f}  "
            f"acc {sm['accuracy']:.2f}  F1w {sm['f1_weighted']:.2f}  "
            f"pF1 {sel:.2f}  gate a {gates['a_mean']:.2f}±{gates['a_std']:.3f} "
            f"v {gates['v_mean']:.2f}±{gates['v_std']:.3f}  "
            f"({time.time()-t0:.0f}s)")

        if sel > best["participant_f1_macro"]:
            best = {**sm, **pm, "epoch": epoch, **{f"gate_{k}": v
                                                   for k, v in gates.items()},
                    "confusion": confusion(ytrue, pred)}
            best_state = copy.deepcopy(eval_model.state_dict())
            best["_probs"], best["_labels"], best["_idx"] = prob, ytrue, vidx
            bad = 0
        else:
            bad += 1
            if bad >= tcfg.patience:
                log(f"    [f{fold}] early stop at epoch {epoch} "
                    f"(no participant-F1 gain for {bad} epochs)")
                break

    return best, best_state, norm
