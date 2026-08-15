"""PyTorch dataset over the validated feature cache.

The cache is produced by scripts/explore_and_validate_dataset.py using
lmvd/features.py -- the same parsing code that was validated, so the training
pipeline cannot drift from what the report checked.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import config as C
from .. import features


class LMVDArrays:
    """All cached features held in RAM (~1.4 GB) and shared across folds.

    Re-reading 1,823 .npz files every fold would dominate runtime, so the load
    happens once and each fold just indexes into these arrays.
    """

    def __init__(self, sample_ids: list[str] | None = None, verbose: bool = True):
        files = sorted(C.CACHE_DIR.glob("*.npz"), key=lambda p: int(p.stem))
        if sample_ids is not None:
            keep = set(sample_ids)
            files = [f for f in files if f.stem in keep]
        if not files:
            raise FileNotFoundError(
                f"No cache in {C.CACHE_DIR}. Run "
                f"scripts/explore_and_validate_dataset.py first.")

        n = len(files)
        self.ids = [f.stem for f in files]
        self.visual = np.zeros((n, C.VISUAL_LEN, C.VISUAL_DIM), np.float32)
        self.audio = np.zeros((n, C.AUDIO_LEN, C.AUDIO_DIM), np.float32)
        self.v_len = np.zeros(n, np.int64)
        self.a_len = np.zeros(n, np.int64)
        self.labels = np.zeros(n, np.int64)
        self.signatures = np.zeros((n, 136), np.float32)

        for i, f in enumerate(files):
            d = np.load(f)
            self.visual[i] = d["visual"]
            self.v_len[i] = int(d["v_len"])
            self.labels[i] = int(d["label"])
            self.signatures[i] = d["signature"]
            # Audio is re-read from source (0.5 GB total, cheap) rather than the
            # cache, so the resampling strategy can change without a 61 GB rebuild.
            self.audio[i], a_len = features.load_audio(f.stem)
            self.a_len[i] = a_len
            if verbose and (i + 1) % 400 == 0:
                print(f"    loaded {i+1}/{n}", flush=True)

        if verbose:
            print(f"  cache loaded: {n} samples, "
                  f"visual {self.visual.shape}, audio {self.audio.shape}, "
                  f"pos rate {self.labels.mean():.4f}")

    def __len__(self):
        return len(self.ids)


class Normalizer:
    """Per-feature standardisation fitted on TRAIN indices only.

    Fitting on the whole dataset would leak validation statistics into training,
    which is exactly the kind of quiet contamination this project is trying to
    avoid. Statistics come from real (non-padded) timesteps only.
    """

    def __init__(self, arrays: LMVDArrays, train_idx: np.ndarray):
        self.v_mean, self.v_std = self._fit(arrays.visual, arrays.v_len, train_idx)
        self.a_mean, self.a_std = self._fit(arrays.audio, arrays.a_len, train_idx)

    @staticmethod
    def _fit(data, lengths, idx):
        chunks = [data[i, : max(int(lengths[i]), 1)] for i in idx]
        stacked = np.concatenate(chunks, axis=0)
        mean = stacked.mean(0)
        std = stacked.std(0)
        std[std < 1e-6] = 1.0          # constant columns (e.g. never-fired AUs)
        return mean.astype(np.float32), std.astype(np.float32)

    def apply_visual(self, x):
        return (x - self.v_mean) / self.v_std

    def apply_audio(self, x):
        return (x - self.a_mean) / self.a_std


class LMVDFold(Dataset):
    """One fold's view of the cached arrays."""

    def __init__(self, arrays: LMVDArrays, indices: np.ndarray,
                 normalizer: Normalizer, train: bool = False,
                 time_mask_ratio: float = 0.15):
        self.a = arrays
        self.idx = np.asarray(indices)
        self.norm = normalizer
        self.train = train
        self.time_mask_ratio = time_mask_ratio

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        v = self.norm.apply_visual(self.a.visual[j])
        au = self.norm.apply_audio(self.a.audio[j])
        v_len, a_len = int(self.a.v_len[j]), int(self.a.a_len[j])

        if self.train and self.time_mask_ratio > 0:
            v = self._time_mask(v, v_len)
            au = self._time_mask(au, a_len)

        # zero the padded tail so masking and normalisation agree
        v[v_len:] = 0.0
        au[a_len:] = 0.0

        return (torch.from_numpy(np.ascontiguousarray(v)),
                torch.from_numpy(np.ascontiguousarray(au)),
                torch.tensor(v_len), torch.tensor(a_len),
                torch.tensor(int(self.a.labels[j])), torch.tensor(j))

    def _time_mask(self, x, length):
        """Blank a random subset of real timesteps (temporal dropout).

        The authors use the same idea (temporalMask, ratio 0.25); at 1.8k samples
        this is one of the few augmentations available for sequence features.
        """
        x = x.copy()
        if length <= 1:
            return x
        k = int(self.time_mask_ratio * length)
        if k > 0:
            sel = np.random.choice(length, k, replace=False)
            x[sel] = 0.0
        return x
