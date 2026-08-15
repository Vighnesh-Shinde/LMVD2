"""Metrics, including the participant-level macro F1 used for checkpointing."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


def sample_metrics(y_true, y_pred) -> dict:
    """Sample-level metrics. 'weighted' mirrors the LMVD paper's reporting."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred) * 100,
        "precision_weighted": precision_score(y_true, y_pred, average="weighted",
                                              zero_division=0) * 100,
        "recall_weighted": recall_score(y_true, y_pred, average="weighted",
                                        zero_division=0) * 100,
        "f1_weighted": f1_score(y_true, y_pred, average="weighted",
                                zero_division=0) * 100,
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0) * 100,
    }


def participant_macro_f1(y_true, y_prob, groups) -> float:
    """Macro F1 computed over PARTICIPANTS, not samples.

    Each participant's clips are pooled (mean predicted probability) into one
    decision, so a participant contributing several vlogs cannot dominate the
    score. This is the checkpoint-selection metric.
    """
    y_true, y_prob, groups = (np.asarray(y_true), np.asarray(y_prob),
                              np.asarray(groups))
    uniq = np.unique(groups)
    pt, pp = [], []
    for g in uniq:
        m = groups == g
        pt.append(int(round(y_true[m].mean())))   # participant-level label
        pp.append(int(y_prob[m].mean() >= 0.5))   # pooled decision
    return f1_score(pt, pp, average="macro", zero_division=0) * 100


def participant_metrics(y_true, y_prob, groups) -> dict:
    y_true, y_prob, groups = (np.asarray(y_true), np.asarray(y_prob),
                              np.asarray(groups))
    uniq = np.unique(groups)
    pt = np.array([int(round(y_true[groups == g].mean())) for g in uniq])
    pp = np.array([int(y_prob[groups == g].mean() >= 0.5) for g in uniq])
    return {
        "participant_accuracy": accuracy_score(pt, pp) * 100,
        "participant_f1_macro": f1_score(pt, pp, average="macro", zero_division=0) * 100,
        "participant_precision_macro": precision_score(pt, pp, average="macro",
                                                       zero_division=0) * 100,
        "participant_recall_macro": recall_score(pt, pp, average="macro",
                                                 zero_division=0) * 100,
        "n_participants": int(len(uniq)),
    }


def confusion(y_true, y_pred) -> list:
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
