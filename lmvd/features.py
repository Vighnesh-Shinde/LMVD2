"""Canonical OpenFace CSV -> feature-tensor logic.

This module is the single source of truth for parsing the LMVD visual features.
Both `scripts/explore_and_validate_dataset.py` (validation + cache build) and the
training `Dataset` import from here, so the pipeline can never drift from what
was validated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------
# sample ids
# --------------------------------------------------------------------------
def sample_id_from_path(path) -> str:
    """'0602.npy' -> '0602'. IDs keep their on-disk zero padding, which is
    inconsistent in LMVD (3-digit for 1-601, 4-digit for 602-1824)."""
    return str(path).split("/")[-1].split(".")[0]


def list_sample_ids() -> list[str]:
    """Sample ids present in BOTH modalities, ordered numerically."""
    audio = {p.stem for p in C.AUDIO_DIR.glob("*.npy")}
    video = {p.stem for p in C.VIDEO_DIR.glob("*.csv")}
    return sorted(audio & video, key=int)


def load_label(sample_id: str) -> int:
    """Labels are stored as the FIRST COLUMN HEADER of `<id>_Depression.csv`.

    The '_Depression' suffix is on every file regardless of class and carries no
    information -- the header is a bare '1' (depressed) or '0' (non-depressed).
    """
    path = C.LABEL_DIR / f"{sample_id}_Depression.csv"
    with open(path) as fh:
        first = fh.readline().strip().split(",")[0].strip()
    return int(first)


# --------------------------------------------------------------------------
# visual features
# --------------------------------------------------------------------------
def normalise_landmarks(lmk_x: np.ndarray, lmk_y: np.ndarray) -> np.ndarray:
    """Make 68-point landmarks invariant to face position and apparent size.

    Raw OpenFace landmarks are pixel coordinates, so they encode where the face
    sits in frame and how close the camera is -- nuisance variables that swamp
    the expression signal. MDDformer feeds them in raw. We centre on the face
    centroid and divide by inter-ocular distance, leaving shape only.

    Returns (N, 136) as [x_0..x_67, y_0..y_67].
    """
    cx = lmk_x.mean(axis=1, keepdims=True)
    cy = lmk_y.mean(axis=1, keepdims=True)
    x = lmk_x - cx
    y = lmk_y - cy

    dx = lmk_x[:, C.LMK_EYE_OUTER_L] - lmk_x[:, C.LMK_EYE_OUTER_R]
    dy = lmk_y[:, C.LMK_EYE_OUTER_L] - lmk_y[:, C.LMK_EYE_OUTER_R]
    scale = np.sqrt(dx ** 2 + dy ** 2)[:, None]
    scale = np.where(scale < 1e-6, 1.0, scale)

    return np.concatenate([x / scale, y / scale], axis=1).astype(np.float32)


def temporal_resample(arr: np.ndarray, target_len: int, mode: str = "uniform"):
    """Reduce a variable-length frame sequence to `target_len` steps.

    mode='uniform'  -> evenly spaced indices across the WHOLE clip.
    mode='mddformer'-> every 6th frame of only the first 5490 frames, i.e. the
                       first ~3 minutes, matching the authors' tcnfeature.py.

    Returns (resampled, true_len) where true_len <= target_len is the number of
    real (non-padded) steps, used to build the transformer padding mask.
    """
    n = arr.shape[0]
    if n == 0:
        return np.zeros((target_len, arr.shape[1]), np.float32), 0

    if mode == "mddformer":
        idx = np.arange(0, min(n, 5490), 6)
    elif n >= target_len:
        idx = np.linspace(0, n - 1, target_len).round().astype(int)
    else:
        idx = np.arange(n)

    idx = idx[:target_len]
    out = np.zeros((target_len, arr.shape[1]), np.float32)
    out[: len(idx)] = arr[idx]
    return out, len(idx)


def extract_visual(csv_path, target_len: int = C.VISUAL_LEN,
                   mode: str = "uniform") -> dict:
    """Parse one OpenFace CSV into the model-ready visual tensor.

    Returns a dict with the feature array, true length, an identity signature,
    and the integrity statistics the validation report needs.
    """
    # skipinitialspace: LMVD headers are written as ", face_id, timestamp, ..."
    df = pd.read_csv(csv_path, usecols=lambda c: c.strip() in set(C.USECOLS),
                     skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]

    n_frames_raw = len(df)
    stats = {
        "n_frames_raw": n_frames_raw,
        "missing_cols": sorted(set(C.USECOLS) - set(df.columns)),
    }
    if n_frames_raw == 0 or stats["missing_cols"]:
        stats.update(duration_s=0.0, fps=0.0, success_rate=0.0,
                     nan_after_fill=0, n_frames_used=0)
        return {"visual": np.zeros((target_len, C.VISUAL_DIM), np.float32),
                "length": 0, "signature": np.zeros(136, np.float32),
                "stats": stats, "ok": False}

    ts = df["timestamp"].to_numpy(dtype=np.float64)
    duration = float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0
    stats["duration_s"] = duration
    stats["fps"] = float(n_frames_raw / duration) if duration > 0 else 0.0

    success = df["success"].to_numpy()
    stats["success_rate"] = float((success == 1).mean())

    # Frames where OpenFace lost the face carry garbage -> blank then
    # forward/back-fill from the nearest tracked frame (authors do the same).
    feat_cols = [c for c in C.USECOLS if c not in C.META_COLS]
    block = df[feat_cols].astype(np.float32)
    block.loc[success == 0, :] = np.nan
    block = block.ffill().bfill()
    stats["nan_after_fill"] = int(block.isna().to_numpy().sum())
    block = block.fillna(0.0)

    lmk = normalise_landmarks(block[C.LMK_X_COLS].to_numpy(),
                              block[C.LMK_Y_COLS].to_numpy())
    per_frame = np.concatenate([
        block[C.AU_R_COLS].to_numpy(np.float32),
        block[C.AU_C_COLS].to_numpy(np.float32),
        lmk,
        block[C.GAZE_COLS].to_numpy(np.float32),
        block[C.POSE_COLS].to_numpy(np.float32),
    ], axis=1)

    visual, true_len = temporal_resample(per_frame, target_len, mode)
    stats["n_frames_used"] = true_len

    # Median landmark shape ~ a face-geometry fingerprint. Used to infer
    # participant identity, which LMVD does not ship (see splits.py).
    signature = np.median(lmk, axis=0).astype(np.float32)

    return {"visual": visual, "length": true_len, "signature": signature,
            "stats": stats, "ok": True}


# --------------------------------------------------------------------------
# audio features
# --------------------------------------------------------------------------
def load_audio(sample_id: str, target_len: int = C.AUDIO_LEN,
               mode: str = "uniform"):
    """Load precomputed VGGish embeddings, (T,128) -> (target_len,128).

    NOTE: LMVD ships no raw audio, only these frozen VGGish vectors, so a
    waveform model (WavLM etc.) cannot be run on this release.

    mode='uniform' samples evenly across the whole clip; mode='mddformer' keeps
    only the first `target_len` steps. The authors truncate, which at a 186-step
    budget discards everything after ~3 minutes for 73% of LMVD (median raw
    length is 378 steps). Uniform costs the same and sees the entire vlog.
    """
    arr = np.load(C.AUDIO_DIR / f"{sample_id}.npy").astype(np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if mode == "mddformer":                  # authors' head-truncation
        n = min(arr.shape[0], target_len)
        out = np.zeros((target_len, C.AUDIO_DIM), np.float32)
        out[:n] = arr[:n]
        return out, n
    return temporal_resample(arr, target_len, "uniform")


def cache_path(sample_id: str):
    return C.CACHE_DIR / f"{sample_id}.npz"
