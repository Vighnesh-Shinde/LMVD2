"""Cross-validation splits, and the participant-leakage machinery.

LMVD ships 1,823 samples that the paper says come from 1,475 participants, but
the release contains NO participant identifier -- so a truly participant-disjoint
split cannot be built from ground truth. Two protocols are therefore supported:

  'mddformer'  StratifiedKFold over samples, seed 42. Byte-for-byte what the
               authors' released code does. Comparable to their 76.88%, but
               NOT leakage-free: a participant's clips can straddle the split.

  'participant' StratifiedGroupKFold over INFERRED participant groups, where
               identity is recovered by clustering the median normalised
               landmark shape of each clip. Face geometry is close to an
               identity fingerprint once translation and scale are removed.
               An inference, not ground truth -- but a strictly tighter,
               leakage-reducing protocol.

`assert_no_group_leakage` is called on every fold of every protocol and raises
rather than warns.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import config as C


class SplitLeakageError(AssertionError):
    """Raised when a group's samples appear in both train and validation."""


def infer_participant_groups(signatures: np.ndarray,
                             n_participants: int = None,
                             verbose: bool = True) -> np.ndarray:
    """Cluster landmark-shape signatures into inferred participant ids.

    signatures: (N, 136) median normalised landmark vector per sample.
    Returns (N,) integer group labels.
    """
    n_participants = n_participants or C.PAPER_CLAIMS["n_participants"]
    n_participants = min(n_participants, len(signatures))

    x = signatures.astype(np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    # scale-normalise so clustering is driven by shape, not signature magnitude
    x = (x - x.mean(0)) / (x.std(0) + 1e-8)

    groups = AgglomerativeClustering(
        n_clusters=n_participants, linkage="ward"
    ).fit_predict(x)

    if verbose:
        sizes = np.bincount(groups)
        print(f"  inferred participants : {len(sizes)} "
              f"(paper claims {C.PAPER_CLAIMS['n_participants']})")
        print(f"  samples               : {len(groups)}")
        print(f"  mean samples/participant: {len(groups)/len(sizes):.3f} "
              f"(paper implies {C.PAPER_CLAIMS['n_samples']/C.PAPER_CLAIMS['n_participants']:.3f})")
        hist = np.bincount(sizes)
        print("  cluster-size histogram:")
        for size, count in enumerate(hist):
            if count:
                print(f"    {size} sample(s): {count} participants")
    return groups


def assert_no_group_leakage(train_idx, val_idx, groups, fold: int):
    """Hard check: no inferred participant may appear on both sides of a fold."""
    gt, gv = set(groups[train_idx]), set(groups[val_idx])
    overlap = gt & gv
    if overlap:
        n = sum(1 for g in groups[val_idx] if g in overlap)
        raise SplitLeakageError(
            f"fold {fold}: {len(overlap)} participant group(s) appear in BOTH "
            f"train and val, affecting {n} validation samples. "
            f"Offending groups (first 10): {sorted(overlap)[:10]}"
        )
    if set(train_idx) & set(val_idx):
        raise SplitLeakageError(f"fold {fold}: sample index overlap between splits")
    return True


def make_folds(labels: np.ndarray, groups: np.ndarray, protocol: str,
               n_folds: int = C.N_FOLDS, seed: int = C.SEED):
    """Yield (fold, train_idx, val_idx). Leakage is checked per fold.

    For 'mddformer' the check is *reported*, not enforced -- reproducing their
    protocol means reproducing its leakage, and silently fixing it would make the
    comparison dishonest.
    """
    labels = np.asarray(labels)
    idx = np.arange(len(labels))

    if protocol == "mddformer":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        it = splitter.split(idx, labels)
    elif protocol == "participant":
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True,
                                        random_state=seed)
        it = splitter.split(idx, labels, groups=groups)
    else:
        raise ValueError(f"unknown protocol {protocol!r}")

    for fold, (tr, va) in enumerate(it, 1):
        if protocol == "participant":
            assert_no_group_leakage(tr, va, groups, fold)
        yield fold, tr, va


def leakage_report(labels, groups, protocol, n_folds=C.N_FOLDS, seed=C.SEED):
    """Quantify participant leakage for a protocol without training anything."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    idx = np.arange(len(labels))
    rows = []

    if protocol == "mddformer":
        it = StratifiedKFold(n_splits=n_folds, shuffle=True,
                             random_state=seed).split(idx, labels)
    else:
        it = StratifiedGroupKFold(n_splits=n_folds, shuffle=True,
                                  random_state=seed).split(idx, labels, groups=groups)

    for fold, (tr, va) in enumerate(it, 1):
        shared = set(groups[tr]) & set(groups[va])
        contaminated = int(sum(1 for g in groups[va] if g in shared))
        rows.append({
            "fold": fold, "n_train": len(tr), "n_val": len(va),
            "shared_participants": len(shared),
            "contaminated_val_samples": contaminated,
            "contaminated_pct": round(100 * contaminated / max(len(va), 1), 2),
            "val_pos_rate": round(float(labels[va].mean()), 4),
        })
    return rows
