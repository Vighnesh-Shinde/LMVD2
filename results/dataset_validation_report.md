# LMVD dataset validation report

Generated 2026-08-15 07:11:27  
Source: `/home/rit/Desktop/Capstone_G2/LMVD/LMVD_Feature`

## Paper claim vs actual data

| Check | Paper | Actual | Result |
|---|---|---|---|
| sample count | 1823 | 1823 | PASS |
| depressed count | 908 | 908 | PASS |
| non-depressed count | 915 | 915 | PASS |
| AU dimensionality | 17 | 17 _r (+18 _c avail) | PASS |
| landmark dims | 68 pts (136) | 136 | PASS |
| gaze dims | 4x12 = 48 | 8 real cols exist | **FAIL** |
| head pose dims | 6 | 6 | PASS |
| raw audio released | yes | 0 media files found | **FAIL** |
| VGGish dim | 128 | 128 | PASS |
| participant ids | 1475 participants | no participant field in release | **FAIL** |
| total hours | 214 | 192.2 | PASS |
| parse integrity | all files readable | 0 failures | PASS |

9/12 passed.

## Feature layout (per frame, 185 dims)

| Block | Dims | Paper |
|---|---|---|
| au_r | 17 | 17 AUs |
| au_c | 18 | not described separately |
| landmarks | 136 | 68 pts |
| gaze | 8 | 4x12=48 |
| pose | 6 | 6 |

## Integrity

- **parse_failures**: 0
- **empty_visual**: 6 ['0711', '0814', '0841', '0973', '1041', '1287']
- **empty_audio**: 0
- **visual_nan**: 0
- **audio_nan**: 0
- **nan_after_fill**: 6 ['0711', '0814', '0841', '0973', '1041', '1287']
- **zero_frames**: 0
- **low_success**: 203 ['026', '047', '081', '093', '111', '116', '118', '213', '227', '237']

## Duration

- min: 1.44
- median: 293.08
- mean: 379.58
- max: 8193.10
- total_hours: 192.21

## Participants

- Paper: 1475 participants, 1823 samples
- **The release contains no participant identifier.** Participant-level splitting is inferred by landmark-signature clustering; see `lmvd/splits.py`.
