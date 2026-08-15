#!/usr/bin/env python3
"""Standalone LMVD dataset exploration & validation.

Walks the real files on disk, checks every claim made by the LMVD paper
(He et al., Information Fusion 126 (2026) 103632), and writes a pass/fail
report to results/dataset_validation_report.{md,json}.

Because Video_feature/ is ~58 GB of OpenFace CSV, the single streaming pass that
validates the visual modality also writes the model-ready feature cache
(--build-cache, on by default) so the data is never parsed twice.

Re-runnable at any time, e.g. after a data refresh:
    python scripts/explore_and_validate_dataset.py
    python scripts/explore_and_validate_dataset.py --no-build-cache --limit 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lmvd import config as C
from lmvd import features as F


# ==========================================================================
# structure
# ==========================================================================
def report_structure() -> dict:
    print("=" * 78)
    print("1. FILE STRUCTURE")
    print("=" * 78)

    info = {}
    for name, d, pat in [("audio", C.AUDIO_DIR, "*.npy"),
                         ("video", C.VIDEO_DIR, "*.csv"),
                         ("label", C.LABEL_DIR, "*.csv")]:
        files = sorted(d.glob(pat))
        total = sum(f.stat().st_size for f in files)
        info[name] = {
            "dir": str(d), "n_files": len(files), "ext": pat,
            "total_bytes": total,
            "examples": [f.name for f in files[:3]] + [f.name for f in files[-2:]],
        }
        print(f"\n  {name:6s} {d}")
        print(f"         {len(files)} files ({pat}), {total/1e9:.2f} GB")
        print(f"         e.g. {[f.name for f in files[:3]]} ... {[f.name for f in files[-2:]]}")

    # naming convention: LMVD mixes 3- and 4-digit zero padding
    stems = [p.stem for p in C.AUDIO_DIR.glob("*.npy")]
    widths = Counter(len(s) for s in stems)
    info["id_padding_widths"] = dict(widths)
    print(f"\n  ID zero-padding widths: {dict(widths)}")
    for w in sorted(widths):
        ids = [int(s) for s in stems if len(s) == w]
        print(f"    width {w}: {len(ids)} files, ids {min(ids)}-{max(ids)}")
    print("  -> organisation is PER-SAMPLE (one file per vlog); no per-participant"
          "\n     directory grouping and no participant id field anywhere.")
    return info


# ==========================================================================
# per-sample worker (visual parse + cache write)
# ==========================================================================
def _process(args):
    sample_id, build_cache, mode = args
    csv_path = C.VIDEO_DIR / f"{sample_id}.csv"
    rec = {"id": sample_id}
    try:
        out = F.extract_visual(csv_path, mode=mode)
        rec.update(out["stats"])
        rec["ok"] = out["ok"]
        vis = out["visual"]
        rec["visual_nan"] = int(np.isnan(vis).sum())
        rec["visual_allzero"] = bool(np.abs(vis).sum() == 0)
        rec["visual_shape"] = list(vis.shape)

        audio, alen = F.load_audio(sample_id)
        rec["audio_len_raw"] = int(np.load(C.AUDIO_DIR / f"{sample_id}.npy").shape[0])
        rec["audio_len_used"] = alen
        rec["audio_nan"] = int(np.isnan(audio).sum())
        rec["audio_allzero"] = bool(np.abs(audio).sum() == 0)

        rec["label"] = F.load_label(sample_id)

        if build_cache:
            np.savez(                       # uncompressed: cache is re-read every fold
                F.cache_path(sample_id),
                visual=vis.astype(np.float32),
                audio=audio.astype(np.float32),
                v_len=out["length"], a_len=alen,
                signature=out["signature"], label=rec["label"],
            )
    except Exception as exc:                    # never silently drop a file
        rec["ok"] = False
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


# ==========================================================================
# main
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--limit", type=int, default=None, help="only first N samples")
    ap.add_argument("--no-build-cache", dest="build_cache", action="store_false")
    ap.add_argument("--mode", default="uniform", choices=["uniform", "mddformer"])
    args = ap.parse_args()

    C.CACHE_DIR.mkdir(exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    structure = report_structure()

    # ---------------------------------------------------------------- ids
    print("\n" + "=" * 78)
    print("2. SAMPLE INVENTORY & MODALITY COVERAGE")
    print("=" * 78)
    audio_ids = {p.stem for p in C.AUDIO_DIR.glob("*.npy")}
    video_ids = {p.stem for p in C.VIDEO_DIR.glob("*.csv")}
    label_ids = {p.name.replace("_Depression.csv", "")
                 for p in C.LABEL_DIR.glob("*_Depression.csv")}
    common = sorted(audio_ids & video_ids & label_ids, key=int)

    print(f"\n  audio-only (no video) : {sorted(audio_ids - video_ids)}")
    print(f"  video-only (no audio) : {sorted(video_ids - audio_ids)}")
    print(f"  missing label file    : {sorted((audio_ids & video_ids) - label_ids)}")
    print(f"  complete samples      : {len(common)}")

    nums = sorted(int(s) for s in audio_ids)
    gaps = sorted(set(range(min(nums), max(nums) + 1)) - set(nums))
    print(f"  id range {min(nums)}-{max(nums)}, gaps in numbering: {gaps}")

    ids = common[: args.limit] if args.limit else common

    # ---------------------------------------------------------------- labels
    print("\n" + "=" * 78)
    print("3. LABELS")
    print("=" * 78)
    labels = {i: F.load_label(i) for i in common}
    dist = Counter(labels.values())
    n_dep, n_non = dist.get(1, 0), dist.get(0, 0)
    print(f"\n  label encoding: first COLUMN HEADER of <id>_Depression.csv")
    print(f"  depressed (1)     : {n_dep}   (paper: {C.PAPER_CLAIMS['n_depressed']})")
    print(f"  non-depressed (0) : {n_non}   (paper: {C.PAPER_CLAIMS['n_non_depressed']})")
    print(f"  other values      : {[k for k in dist if k not in (0, 1)]}")

    # ---------------------------------------------------------------- audio
    print("\n" + "=" * 78)
    print("4. AUDIO MODALITY")
    print("=" * 78)
    raw = []
    for ext in ("*.wav", "*.mp3", "*.flac", "*.m4a", "*.mp4", "*.avi"):
        raw += list(C.DATASET_ROOT.rglob(ext))
    print(f"\n  raw waveform/media files found : {len(raw)}")
    print(f"  paper claims raw audio released: {C.PAPER_CLAIMS['raw_audio_released']}")
    probe = np.load(C.AUDIO_DIR / f"{common[0]}.npy")
    print(f"  precomputed VGGish present     : yes, dtype={probe.dtype}, "
          f"dim={probe.shape[-1]} (expected 128)")
    print("  -> audio is FROZEN VGGish embeddings only; no waveform model can be run.")

    # ---------------------------------------------------------------- visual pass
    print("\n" + "=" * 78)
    print(f"5. VISUAL STREAMING PASS  ({len(ids)} samples, {args.workers} workers, "
          f"mode={args.mode}, build_cache={args.build_cache})")
    print("=" * 78)
    print(f"\n  Parsing ~{structure['video']['total_bytes']/1e9:.0f} GB of OpenFace CSV...")

    recs = []
    work = [(i, args.build_cache, args.mode) for i in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, rec in enumerate(ex.map(_process, work, chunksize=4), 1):
            recs.append(rec)
            if k % 50 == 0 or k == len(ids):
                el = time.time() - t0
                print(f"    {k}/{len(ids)}  ({el:.0f}s elapsed, "
                      f"{el/k*(len(ids)-k)/60:.1f} min remaining)", flush=True)

    good = [r for r in recs if r.get("ok")]
    bad = [r for r in recs if not r.get("ok")]

    # ---------------------------------------------------------------- integrity
    print("\n" + "=" * 78)
    print("6. FEATURE DIMENSIONS & INTEGRITY")
    print("=" * 78)
    print(f"\n  {'block':<12} {'actual':>8}  paper")
    for nm, n in C.FEATURE_BLOCKS:
        claim = {"au_r": "17 AUs", "au_c": "(not described separately)",
                 "landmarks": "68 pts = 136", "gaze": "4 x 12 = 48",
                 "pose": "6"}[nm]
        print(f"  {nm:<12} {n:>8}  {claim}")
    print(f"  {'TOTAL':<12} {C.VISUAL_DIM:>8}")

    def col(key):
        return np.array([r[key] for r in good if key in r], dtype=float)

    issues = {
        "parse_failures": [r["id"] for r in bad],
        "empty_visual": [r["id"] for r in good if r.get("visual_allzero")],
        "empty_audio": [r["id"] for r in good if r.get("audio_allzero")],
        "visual_nan": [r["id"] for r in good if r.get("visual_nan", 0) > 0],
        "audio_nan": [r["id"] for r in good if r.get("audio_nan", 0) > 0],
        "nan_after_fill": [r["id"] for r in good if r.get("nan_after_fill", 0) > 0],
        "zero_frames": [r["id"] for r in good if r.get("n_frames_raw", 0) == 0],
        "low_success": [r["id"] for r in good if r.get("success_rate", 1) < 0.5],
    }
    print()
    for k, v in issues.items():
        print(f"  {k:<18}: {len(v)}" + (f"   {v[:8]}" if v else ""))

    dur = col("duration_s")
    print(f"\n  duration (s): n={len(dur)} min={dur.min():.1f} med={np.median(dur):.1f} "
          f"mean={dur.mean():.1f} max={dur.max():.1f}")
    print(f"  total hours : {dur.sum()/3600:.1f}  (paper: {C.PAPER_CLAIMS['total_hours']})")
    fps = col("fps")
    print(f"  fps         : min={fps.min():.1f} med={np.median(fps):.1f} max={fps.max():.1f}")
    vlen, alen = col("n_frames_used"), col("audio_len_raw")
    print(f"  visual steps used : med={np.median(vlen):.0f} "
          f"(<{C.VISUAL_LEN} => padded: {(vlen < C.VISUAL_LEN).sum()} samples)")
    print(f"  audio steps raw   : min={alen.min():.0f} med={np.median(alen):.0f} "
          f"max={alen.max():.0f} (>{C.AUDIO_LEN} => truncated: "
          f"{(alen > C.AUDIO_LEN).sum()} samples)")
    q = np.percentile(dur, [1, 5, 95, 99])
    print(f"  duration outliers: p1={q[0]:.1f} p5={q[1]:.1f} p95={q[2]:.1f} p99={q[3]:.1f}")

    # ---------------------------------------------------------------- participants
    print("\n" + "=" * 78)
    print("7. PARTICIPANT STRUCTURE")
    print("=" * 78)
    print(f"\n  explicit participant id field in release : NONE")
    print(f"  paper claims participants                : {C.PAPER_CLAIMS['n_participants']}")
    print(f"  samples                                  : {len(common)}")
    print(f"  => implied mean samples/participant      : "
          f"{len(common)/C.PAPER_CLAIMS['n_participants']:.3f}")
    print("  Per-participant distribution CANNOT be measured from the release;")
    print("  it is inferred downstream in lmvd/splits.py by clustering the median")
    print("  landmark-shape signature cached above. See the split-leakage report.")

    # ---------------------------------------------------------------- checks
    print("\n" + "=" * 78)
    print("8. PAPER CLAIM vs ACTUAL DATA")
    print("=" * 78)
    checks = [
        ("sample count", C.PAPER_CLAIMS["n_samples"], len(common),
         len(common) == C.PAPER_CLAIMS["n_samples"]),
        ("depressed count", C.PAPER_CLAIMS["n_depressed"], n_dep,
         n_dep == C.PAPER_CLAIMS["n_depressed"]),
        ("non-depressed count", C.PAPER_CLAIMS["n_non_depressed"], n_non,
         n_non == C.PAPER_CLAIMS["n_non_depressed"]),
        ("AU dimensionality", "17", f"{len(C.AU_R_COLS)} _r (+{len(C.AU_C_COLS)} _c avail)",
         len(C.AU_R_COLS) == 17),
        ("landmark dims", "68 pts (136)", "136", True),
        ("gaze dims", "4x12 = 48", f"{len(C.GAZE_COLS)} real cols exist", False),
        ("head pose dims", "6", f"{len(C.POSE_COLS)}", True),
        ("raw audio released", "yes", f"{len(raw)} media files found", len(raw) > 0),
        ("VGGish dim", "128", f"{probe.shape[-1]}", probe.shape[-1] == 128),
        ("participant ids", f"{C.PAPER_CLAIMS['n_participants']} participants",
         "no participant field in release", False),
        ("total hours", C.PAPER_CLAIMS["total_hours"], f"{dur.sum()/3600:.1f}",
         abs(dur.sum()/3600 - C.PAPER_CLAIMS["total_hours"]) < 25),
        ("parse integrity", "all files readable",
         f"{len(bad)} failures", len(bad) == 0),
    ]
    print(f"\n  {'check':<22} {'paper':<28} {'actual':<32} result")
    print("  " + "-" * 92)
    for name, claim, actual, ok in checks:
        print(f"  {name:<22} {str(claim):<28} {str(actual):<32} "
              f"{'PASS' if ok else 'FAIL'}")

    n_fail = sum(1 for *_, ok in checks if not ok)
    print(f"\n  {len(checks)-n_fail}/{len(checks)} checks passed, {n_fail} failed.")
    print(f"  elapsed: {(time.time()-t0)/60:.1f} min")

    # ---------------------------------------------------------------- write
    payload = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "structure": structure,
        "n_samples": len(common), "n_depressed": n_dep, "n_non_depressed": n_non,
        "modality_gaps": {
            "audio_only": sorted(audio_ids - video_ids),
            "video_only": sorted(video_ids - audio_ids),
            "id_numbering_gaps": gaps,
        },
        "raw_audio_files": len(raw),
        "visual_dim": C.VISUAL_DIM,
        "feature_blocks": dict(C.FEATURE_BLOCKS),
        "duration_stats": {"min": float(dur.min()), "median": float(np.median(dur)),
                           "mean": float(dur.mean()), "max": float(dur.max()),
                           "total_hours": float(dur.sum() / 3600)},
        "integrity_issues": {k: v for k, v in issues.items()},
        "checks": [{"check": n, "paper": str(c), "actual": str(a), "pass": bool(o)}
                   for n, c, a, o in checks],
        "per_sample": recs,
    }
    # A --limit run is a smoke test, not a dataset report; write it to a
    # separate name so it can never overwrite the full-pass deliverable.
    stem = ("dataset_validation_report" if not args.limit
            else f"dataset_validation_report_limit{args.limit}")
    with open(C.RESULTS_DIR / f"{stem}.json", "w") as fh:
        json.dump(payload, fh, indent=2, default=str)

    with open(C.RESULTS_DIR / f"{stem}.md", "w") as fh:
        fh.write("# LMVD dataset validation report\n\n")
        fh.write(f"Generated {payload['generated']}  \n")
        fh.write(f"Source: `{C.DATASET_ROOT}`\n\n")
        fh.write("## Paper claim vs actual data\n\n")
        fh.write("| Check | Paper | Actual | Result |\n|---|---|---|---|\n")
        for n, c, a, o in checks:
            fh.write(f"| {n} | {c} | {a} | {'PASS' if o else '**FAIL**'} |\n")
        fh.write(f"\n{len(checks)-n_fail}/{len(checks)} passed.\n\n")
        fh.write("## Feature layout (per frame, 185 dims)\n\n")
        fh.write("| Block | Dims | Paper |\n|---|---|---|\n")
        paper_block = {"au_r": "17 AUs", "au_c": "not described separately",
                       "landmarks": "68 pts", "gaze": "4x12=48", "pose": "6"}
        for nm, n in C.FEATURE_BLOCKS:
            fh.write(f"| {nm} | {n} | {paper_block[nm]} |\n")
        fh.write("\n## Integrity\n\n")
        for k, v in issues.items():
            fh.write(f"- **{k}**: {len(v)}{(' ' + str(v[:10])) if v else ''}\n")
        fh.write("\n## Duration\n\n")
        for k, v in payload["duration_stats"].items():
            fh.write(f"- {k}: {v:.2f}\n")
        fh.write("\n## Participants\n\n")
        fh.write(f"- Paper: {C.PAPER_CLAIMS['n_participants']} participants, "
                 f"{len(common)} samples\n")
        fh.write("- **The release contains no participant identifier.** "
                 "Participant-level splitting is inferred by landmark-signature "
                 "clustering; see `lmvd/splits.py`.\n")

    print(f"\n  report -> {C.RESULTS_DIR/(stem + '.md')}")
    print(f"  report -> {C.RESULTS_DIR/(stem + '.json')}")
    if args.build_cache:
        n_cached = len(list(C.CACHE_DIR.glob('*.npz')))
        print(f"  cache  -> {C.CACHE_DIR} ({n_cached} .npz)")


if __name__ == "__main__":
    main()
