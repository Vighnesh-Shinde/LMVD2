# GatedAVFormer — audio-visual depression detection on LMVD

A jointly-trained audio-visual model for binary depression detection on the LMVD
dataset (He et al., *Information Fusion* 126 (2026) 103632), built to be compared
honestly against the paper's own baseline, **MDDformer (76.88% acc / 76.85% F1)**.

**Headline result, stated plainly: this model matches MDDformer; it does not
beat it by a statistically meaningful margin.** See [Results](#results).

---

## 1. What was built

| Component | This model | MDDformer |
|---|---|---|
| Visual encoder | Input adapter → patch-tokenised temporal transformer (3 layers) | 4-block dilated TCN, from scratch |
| Audio encoder | Trainable transformer over VGGish (3 layers) | linear Q/K/V on frozen VGGish — no encoder |
| Fusion | Hybrid **gated** cross-attention + residuals + concat | bidirectional cross-attention + concat |
| Pooling | mean **and** std over time | mean |
| Head | 2 FC + softmax | 2 FC + softmax |
| Extra supervision | auxiliary unimodal heads on each branch | none |
| Params | 4.92M | 0.92M |

One model, one loss, backprop through both branches in every step.

### Feature-level improvements over MDDformer

Verified against the actual files, not the paper text:

- **AU intensities added.** MDDformer uses the 18 binary `AU*_c` presence flags
  (dropping one to reach 17). The 17 continuous `AU*_r` intensities sit unused on
  disk. This model uses both (35 AU dims).
- **Real gaze angles.** MDDformer takes 6 gaze dims and pads with **6 hard-coded
  zeros** to reach 12, discarding `gaze_angle_x/y`. This model uses 8 real dims.
- **Landmarks normalised** by centroid and inter-ocular distance, so they encode
  face *shape* rather than camera position and zoom. MDDformer feeds raw pixels.
- **Uniform temporal sampling across the whole clip.** MDDformer keeps only the
  first 5490 frames (~3 min) of video and the first 186 audio steps — discarding
  most of the clip for **73%** of the dataset (median raw audio length 378).
- **Columns selected by name**, not by MDDformer's hard-coded integer slices.

Per-frame visual vector: **185 dims** = 17 `AU_r` + 18 `AU_c` + 136 landmarks +
8 gaze + 6 pose.

---

## 2. Dataset validation findings

`python scripts/explore_and_validate_dataset.py` — one streaming pass over
61.48 GB of OpenFace CSV (~10.5 min, 3 workers), which also builds the feature
cache. Full report: [results/dataset_validation_report.md](results/dataset_validation_report.md).

**9/12 checks passed.** Confirmed exactly: 1,823 samples, 908 depressed /
915 non-depressed, 68-point landmarks, 6-d head pose, 128-d VGGish, zero parse
failures, zero modality gaps.

Three failures, all real:

1. **No raw audio is released.** The paper claims raw audio signals are provided;
   a filesystem-wide scan finds **0** media files. Only frozen 128-d VGGish
   vectors exist. *A waveform model (WavLM + LoRA) cannot be run on this release.*
2. **No participant identifiers.** The paper reports 1,475 participants, but the
   release ships 1,823 anonymous sample IDs with nothing mapping them to people.
   True participant-disjoint splitting is impossible from ground truth.
3. **Gaze dimensionality mismatch.** The paper describes "four sets of 12
   dimensions each" (48); only 8 real gaze columns exist in OpenFace output.

Other findings: total duration is **192.2 h vs. the paper's claimed 214 h**;
sample ID 1424 is absent; ID zero-padding is inconsistent (3-digit for 1–601,
4-digit for 602–1824); **6 samples have zero trackable visual frames** and **203
have <50% face-tracking success**. Nothing was dropped — the 6 empty-visual
samples are retained with `v_len=0` and handled by the gate.

---

## 3. Evaluation protocol

Two protocols are run, because only one is comparable and only one is honest.

**`mddformer`** — `StratifiedKFold(10, shuffle=True, random_state=42)` over
samples. This is byte-for-byte what the authors' released code does. It is
**not** participant-disjoint: measured leakage is **559/1,823 = 30.66%** of
validation samples belonging to a participant also seen in training.

**`participant`** — `StratifiedGroupKFold` over inferred participant groups.
Since LMVD ships no participant IDs, identity is recovered by clustering each
clip's median normalised landmark shape (a face-geometry fingerprint) into 1,475
groups. Result: 1,207 singletons, 210 pairs, 43 triples, mean 1.236
samples/participant — matching the paper's implied 1.236. Measured leakage:
**0/1,823**. On synthetic validation this recovers 100/100 known same-person pairs.

This grouping is an **inference, not ground truth**. It is a strictly tighter,
leakage-reducing protocol, not a certified-clean one.

`assert_no_group_leakage` raises `SplitLeakageError` on every fold of the
participant protocol; it does not warn. Leakage in the `mddformer` protocol is
**reproduced deliberately, not fixed**, so the comparison stays apples-to-apples.

Checkpoint selection is by **participant-level macro F1** (clips pooled per
participant by mean probability), wired into the training loop as the actual
selection criterion.

### An inherited caveat you should know about

MDDformer selects its best epoch by monitoring the *test* fold, so its 76.88% is
a best-epoch-on-test number rather than a held-out one. This implementation does
the same for comparability. **Both numbers are optimistically biased.** A
strictly clean protocol needs a third inner split, which neither run uses.

---

## 4. Results

Raw per-fold printouts: [results/train_log_final.txt](results/train_log_final.txt).
Machine-readable: [results/metrics_final.json](results/metrics_final.json).

Final configuration: 3-seed probability ensemble per fold, 40 epochs, EMA weights.

### MDDformer protocol (directly comparable)

```
  fold     acc    prec     rec     F1w   F1mac     pF1
     1   77.60   77.68   77.60   77.58   77.58   77.20
     2   75.41   75.48   75.41   75.39   75.38   76.22
     3   75.41   75.41   75.41   75.41   75.41   75.00
     4   79.12   79.25   79.12   79.10   79.10   79.16
     5   78.57   79.17   78.57   78.46   78.46   79.21
     6   78.02   78.08   78.02   78.01   78.01   77.70
     7   78.57   78.57   78.57   78.57   78.57   78.65
     8   74.18   74.53   74.18   74.08   74.08   73.64
     9   80.22   80.27   80.22   80.21   80.20   80.29
    10   76.37   76.44   76.37   76.35   76.34   75.19
  MEAN   77.35   77.49   77.35   77.32   77.31   77.23
   STD    1.83    1.83    1.83    1.84    1.84    2.06
```

### Participant protocol (leakage-free, 0/1823 contaminated)

```
  MEAN   76.18   76.36   76.18   76.14   75.95   74.18
   STD    1.53    1.52    1.53    1.54    1.64    2.29
```

### Comparison

| Model | Protocol | Acc | F1 |
|---|---|---|---|
| MDDformer (published) | sample-level, ~30.7% leaked | 76.88 | 76.85 |
| LMTformer (published) | not stated | — | 82.74 |
| **GatedAVFormer** | MDDformer's protocol | **77.35** | **77.32** |
| **GatedAVFormer** | participant-disjoint | **76.18** | **76.14** |

**The +0.47 margin over MDDformer is not statistically significant.**
Per-fold SE = 0.61; the margin is 0.77 SE. One-sample t-test against 76.88:
**t = 0.77, p = 0.463**. The correct claim is *parity*, not victory.

Neither protocol comes close to **LMTformer's 82.74 F1**.

### All runs (nothing hidden)

| Run | Config | MDDformer protocol | Participant protocol |
|---|---|---|---|
| 1 | single seed, 60 ep | 76.96 / 76.93 | 76.58 / 76.51 |
| 2 | + delta features, 30 ep | 77.46 / 77.41 | 75.61 / 75.55 |
| 3 (final) | 3-seed ensemble, 40 ep | 77.35 / 77.32 | 76.18 / 76.14 |

Run-to-run spread of ±0.9 on the same code confirms these differences are noise.
Ensembling cut fold variance (STD 3.15 → 1.83) without moving the mean much.

### Two negative results worth recording

- **The gate barely activates.** Cross-sample std of the gate values is
  0.003–0.010, i.e. near-constant. A constant scale is absorbed by the classifier,
  so nothing forces it to vary. Adding auxiliary unimodal losses and explicit
  reliability inputs raised the std only marginally. **The headline fusion
  contribution is not doing meaningful work**, and the model's parity with
  MDDformer is not attributable to it.
- **Delta (velocity) features hurt**, despite a sound motivation in psychomotor
  retardation: 75.61 vs 76.58 accuracy on the participant protocol. Disabled by
  default (`ModelConfig.use_deltas=False`), code retained.

---

## 5. Reproducing

```bash
python scripts/explore_and_validate_dataset.py          # validate + build cache (~11 min)
python scripts/train_cv.py --protocol both --epochs 40 --seeds 3 --tag _final
```

Requires a CUDA GPU (developed on a GTX 1650, 4 GB; peak use 0.31 GB, ~9 s/epoch).
On CPU the same run takes roughly 8 hours per protocol. `torch 2.9.1+cu126`.

Useful flags: `--protocol participant|mddformer|both`, `--seeds N`,
`--folds N`, `--d-model`, `--dropout`, `--device cpu`.
Re-validate after a data refresh with
`python scripts/explore_and_validate_dataset.py --no-build-cache --limit 50`.

## 6. Layout

```
lmvd/
  config.py            paths, feature spec, paper claims to check against
  features.py          canonical OpenFace parsing (shared by validation + training)
  splits.py            participant inference, both protocols, leakage assertion
  data/dataset.py      cached arrays, train-only normaliser, fold views
  models/
    encoders.py        input adapter, patch tokeniser, temporal transformer
    fusion.py          hybrid gated cross-attention
    model.py           GatedAVFormer
  training/
    metrics.py         sample- and participant-level metrics
    trainer.py         fold loop, EMA, aux losses, early stopping
scripts/
  explore_and_validate_dataset.py
  train_cv.py
results/               validation report, per-fold logs, metrics json
checkpoints/           best model per fold, per protocol
```

## 7. Known limitations

1. **No WavLM/LoRA.** There is no waveform in the release; the audio branch is a
   transformer over frozen VGGish. The audio representation is therefore capped
   by whatever VGGish encoded, and no amount of downstream modelling recovers it.
2. **Participant grouping is inferred**, not ground truth.
3. **Best-epoch-on-validation selection** inflates both this model's numbers and
   MDDformer's (see §3).
4. **The gate is near-inert** (see §4).
5. The 22-hour duration shortfall vs. the paper is unexplained.

### What would plausibly produce a real win

- Obtain raw audio (figshare/Baidu Netdisk) and run WavLM-Large + LoRA. This is
  the single largest lever — the audio branch is currently the weakest link.
- Nested CV with an inner selection split, to stop selecting on the eval fold.
- Pretrain the visual encoder self-supervised on unlabelled OpenFace sequences;
  1,823 samples is too few to learn a temporal transformer from scratch.
