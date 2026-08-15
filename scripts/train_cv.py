#!/usr/bin/env python3
"""10-fold cross-validation for GatedAVFormer on LMVD.

    python scripts/train_cv.py --protocol participant
    python scripts/train_cv.py --protocol mddformer
    python scripts/train_cv.py --protocol both --epochs 40

Checkpoint selection within each fold is by participant-level macro F1.
Every fold of the participant protocol is asserted leakage-free before training.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lmvd import config as C
from lmvd import splits
from lmvd.data.dataset import LMVDArrays
from lmvd.models.model import ModelConfig
from lmvd.training.metrics import participant_metrics, sample_metrics, confusion
from lmvd.training.trainer import TrainConfig, train_fold


def run_protocol(protocol, arrays, groups, mcfg, tcfg, args, log):
    log("\n" + "=" * 78)
    log(f"PROTOCOL: {protocol}")
    log("=" * 78)

    leak = splits.leakage_report(arrays.labels, groups, protocol, args.folds, C.SEED)
    log("\n  participant-leakage check per fold:")
    log(f"  {'fold':>4} {'train':>7} {'val':>6} {'shared_ppl':>11} "
        f"{'contam_val':>11} {'contam%':>8} {'val_pos':>8}")
    for r in leak:
        log(f"  {r['fold']:>4} {r['n_train']:>7} {r['n_val']:>6} "
            f"{r['shared_participants']:>11} {r['contaminated_val_samples']:>11} "
            f"{r['contaminated_pct']:>8} {r['val_pos_rate']:>8}")
    total_contam = sum(r["contaminated_val_samples"] for r in leak)
    log(f"  TOTAL contaminated validation samples: {total_contam} / {len(arrays)}"
        f"  ({100*total_contam/len(arrays):.2f}%)")
    if protocol == "participant":
        log("  -> enforced participant-disjoint; assertion raises on any overlap.")
    else:
        log("  -> MDDformer's own protocol; leakage REPRODUCED, not fixed, so the"
            "\n     comparison to their 76.88% stays apples-to-apples.")

    ckpt_dir = C.CHECKPOINT_DIR / protocol
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    fold_results, oof_prob, oof_true, oof_idx = [], [], [], []
    t_start = time.time()

    for fold, tr, va in splits.make_folds(arrays.labels, groups, protocol,
                                          args.folds, C.SEED):
        log(f"\n  --- fold {fold}/{args.folds}  train {len(tr)}  val {len(va)} ---")

        # Seed ensemble: train `args.seeds` independent models on the SAME fold
        # and average their validation probabilities. Fold-to-fold std is ~2.3,
        # so a single run's margin over MDDformer sits inside the noise;
        # averaging seeds cuts the variance that selection noise introduces.
        seed_probs, seed_best, state = [], None, None
        for s in range(args.seeds):
            best_s, state_s, _ = train_fold(arrays, tr, va, groups, fold, mcfg,
                                            tcfg, log, seed=C.SEED + s)
            seed_probs.append(best_s["_probs"])
            if seed_best is None or (best_s["participant_f1_macro"]
                                     > seed_best["participant_f1_macro"]):
                seed_best, state = best_s, state_s
            if args.seeds > 1:
                log(f"    [f{fold}] seed {s} pF1 "
                    f"{best_s['participant_f1_macro']:.2f}")

        prob = np.mean(seed_probs, axis=0)
        ytrue, vidx = seed_best["_labels"], seed_best["_idx"]
        pred = (prob >= 0.5).astype(int)
        best = {**sample_metrics(ytrue, pred),
                **participant_metrics(ytrue, prob, groups[vidx]),
                "epoch": seed_best["epoch"],
                "confusion": confusion(ytrue, pred),
                "n_seeds": args.seeds}

        oof_prob.append(prob)
        oof_true.append(ytrue)
        oof_idx.append(vidx)

        torch.save({"model_state": state, "model_config": mcfg.__dict__,
                    "fold": fold, "protocol": protocol, "metrics": best},
                   ckpt_dir / f"fold{fold}.pt")

        log(f"    [f{fold}] BEST acc {best['accuracy']:.2f}  "
            f"F1w {best['f1_weighted']:.2f}  participant-F1 "
            f"{best['participant_f1_macro']:.2f}")
        fold_results.append({"fold": fold, **{k: v for k, v in best.items()
                                              if not k.startswith("_")}})

    # -------- aggregate
    prob = np.concatenate(oof_prob)
    true = np.concatenate(oof_true)
    idx = np.concatenate(oof_idx)
    pred = (prob >= 0.5).astype(int)

    pooled = {**sample_metrics(true, pred),
              **participant_metrics(true, prob, groups[idx]),
              "confusion": confusion(true, pred)}

    keys = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted",
            "f1_macro", "participant_f1_macro", "participant_accuracy"]
    mean = {k: float(np.mean([f[k] for f in fold_results])) for k in keys}
    std = {k: float(np.std([f[k] for f in fold_results])) for k in keys}

    log(f"\n  --- {protocol}: per-fold ---")
    log(f"  {'fold':>4} {'acc':>7} {'prec':>7} {'rec':>7} {'F1w':>7} "
        f"{'F1mac':>7} {'pF1':>7} {'ep':>4}")
    for f in fold_results:
        log(f"  {f['fold']:>4} {f['accuracy']:>7.2f} {f['precision_weighted']:>7.2f} "
            f"{f['recall_weighted']:>7.2f} {f['f1_weighted']:>7.2f} "
            f"{f['f1_macro']:>7.2f} {f['participant_f1_macro']:>7.2f} "
            f"{f['epoch']:>4}")
    log(f"  {'MEAN':>4} {mean['accuracy']:>7.2f} {mean['precision_weighted']:>7.2f} "
        f"{mean['recall_weighted']:>7.2f} {mean['f1_weighted']:>7.2f} "
        f"{mean['f1_macro']:>7.2f} {mean['participant_f1_macro']:>7.2f}")
    log(f"  {'STD':>4} {std['accuracy']:>7.2f} {std['precision_weighted']:>7.2f} "
        f"{std['recall_weighted']:>7.2f} {std['f1_weighted']:>7.2f} "
        f"{std['f1_macro']:>7.2f} {std['participant_f1_macro']:>7.2f}")

    log(f"\n  --- {protocol}: pooled out-of-fold (all {len(true)} predictions) ---")
    for k in ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted",
              "f1_macro", "participant_f1_macro", "participant_accuracy"]:
        log(f"    {k:<26} {pooled[k]:.2f}")
    log(f"    confusion [[TN,FP],[FN,TP]]  {pooled['confusion']}")

    log(f"\n  --- {protocol} vs published ---")
    log(f"    MDDformer   acc 76.88 / F1 76.85   (sample-level StratifiedKFold)")
    log(f"    LMTformer   F1 82.74")
    log(f"    ours        acc {mean['accuracy']:.2f} / F1 {mean['f1_weighted']:.2f}"
        f"   (delta acc {mean['accuracy']-76.88:+.2f}, "
        f"F1 {mean['f1_weighted']-76.85:+.2f})")

    return {
        "protocol": protocol,
        "leakage_report": leak,
        "total_contaminated_val_samples": total_contam,
        "per_fold": fold_results,
        "mean": mean, "std": std,
        "pooled_out_of_fold": pooled,
        "runtime_min": (time.time() - t_start) / 60,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="both",
                    choices=["participant", "mddformer", "both"])
    ap.add_argument("--folds", type=int, default=C.N_FOLDS)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seeds", type=int, default=1,
                    help="models per fold, probability-averaged")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    C.RESULTS_DIR.mkdir(exist_ok=True)
    log_path = C.RESULTS_DIR / f"train_log{args.tag}.txt"
    fh = open(log_path, "w")

    def log(msg=""):
        print(msg, flush=True)
        fh.write(str(msg) + "\n")
        fh.flush()

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    log("=" * 78)
    log("LMVD  GatedAVFormer  10-fold cross-validation")
    log("=" * 78)

    log("\nLoading validated feature cache...")
    arrays = LMVDArrays()

    log("\nInferring participant groups from landmark-shape signatures...")
    groups = splits.infer_participant_groups(arrays.signatures)

    mcfg = ModelConfig(visual_dim=arrays.visual.shape[-1],
                       audio_dim=arrays.audio.shape[-1],
                       d_model=args.d_model, dropout=args.dropout)
    tcfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size,
                       lr=args.lr, num_workers=args.workers,
                       **({"device": args.device} if args.device else {}))

    from lmvd.models.model import GatedAVFormer
    summary = GatedAVFormer(mcfg).param_summary()
    log("\nModel parameters:")
    for k, v in summary.items():
        if k != "config":
            log(f"  {k:<16} {v:,}")
    log(f"  (MDDformer: 920,000)")
    log(f"\nDevice: {tcfg.device}")

    protocols = (["participant", "mddformer"] if args.protocol == "both"
                 else [args.protocol])
    out = {}
    for p in protocols:
        out[p] = run_protocol(p, arrays, groups, mcfg, tcfg, args, log)

    payload = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": summary, "train_config": tcfg.to_dict(),
        "n_samples": len(arrays),
        "n_inferred_participants": int(len(np.unique(groups))),
        "baselines": {
            "MDDformer": {"accuracy": 76.88, "f1": 76.85,
                          "precision": 77.02, "recall": 76.88,
                          "params": 920000,
                          "protocol": "StratifiedKFold over samples (not participant-disjoint)"},
            "LMTformer": {"f1": 82.74},
        },
        "results": out,
    }
    with open(C.RESULTS_DIR / f"metrics{args.tag}.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)
    log(f"\nSaved -> {C.RESULTS_DIR/f'metrics{args.tag}.json'}")
    log(f"Saved -> {log_path}")
    fh.close()


if __name__ == "__main__":
    main()
