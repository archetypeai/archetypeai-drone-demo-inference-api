#!/usr/bin/env python3
"""Stage 1b: check the extracted recordings before embedding anything. Read-only, no API key.

    python prep/preflight_data.py

Reads what Stage 0b wrote in data/raw/ (never its in-memory state): segments per class against the
DroneRF paper, both receivers per segment, each file against its metadata, equal lengths, no
duplicates, integer range and clipping, recordings that are silent or partly dead, DC offset, and
enough segments per class for Stage 3's 5-fold grouped split. Exit status is non-zero only on FAIL.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prep.extract import CODES, SAMPLE_RATE
from report import Report

EXPECTED = {c: 21 for c in CODES} | {"00000": 41, "10111": 18}   # Table 1 of the dataset's paper: 227
FOLDS = 5
BLOCK = 10_000                       # 0.25 ms: a stretch this long with no signal at all is a dead stretch


def main() -> int:
    r = Report("Stage 1b: data preflight (data/raw/)")
    metas = sorted(glob.glob("data/raw/*/*.sigmf-meta"))
    if not metas:
        r.add("FAIL", "recordings present", "none in data/raw/: run prep/extract.py")
        return r.finish()

    files = {}
    for p in metas:
        g = json.load(open(p))["global"]
        files[(g["dronerf:code"], g["dronerf:segment"], g["dronerf:receiver"])] = (p.removesuffix(".sigmf-meta"), g)

    segs = collections.defaultdict(set)
    for code, seg, half in files:
        segs[(code, seg)].add(half)
    per_code = collections.Counter(code for code, _ in segs)
    r.check(dict(per_code) == EXPECTED, "segments per class", f"{len(segs)} segments, as in the paper",
            f"got {dict(sorted(per_code.items()))}, expected {EXPECTED}")
    unpaired = [f"{c}_{s:02d}" for (c, s), h in segs.items() if h != {"L", "H"}]
    r.check(not unpaired, "both receivers per segment", "L and H for every segment", f"{len(unpaired)} without both: {unpaired[:5]}")
    folder = [b for (code, _, _), (b, _) in files.items() if os.path.basename(os.path.dirname(b)) != code]
    r.check(not folder, "folder matches code", "every file", f"{len(folder)} in another code's folder")

    bad_meta, sizes, hashes, ranges, rms, dc, clipped, dead = [], {}, collections.defaultdict(list), [], {}, [], [], []
    for key, (b, g) in sorted(files.items()):
        if g["core:datatype"] != "ri16_le" or g["core:sample_rate"] != SAMPLE_RATE or key[0] not in CODES:
            bad_meta.append(os.path.basename(b))
        n_bytes = os.path.getsize(b + ".sigmf-data")
        sizes[key] = n_bytes // 2
        raw = open(b + ".sigmf-data", "rb").read()
        hashes[hashlib.sha1(raw).hexdigest()].append(os.path.basename(b))
        x = np.frombuffer(raw, "<i2").astype(np.float32)
        ranges.append((x.min(), x.max()))
        peak = np.abs(x).max()
        if peak and np.mean(np.abs(x) == peak) > 1e-4:          # many samples pinned at the extreme
            clipped.append(os.path.basename(b))
        dc.append(abs(x.mean()))
        xc = x - x.mean()
        rms[key] = float(np.sqrt(np.mean(xc ** 2)))
        blocks = np.sqrt(np.mean(xc[: len(xc) // BLOCK * BLOCK].reshape(-1, BLOCK) ** 2, axis=1))
        if np.mean(blocks < 0.1 * np.median(blocks)) > 0.05:
            dead.append(os.path.basename(b))

    r.check(not bad_meta, "metadata", f"ri16_le at {SAMPLE_RATE / 1e6:.0f} MS/s, known code, in every file",
            f"{len(bad_meta)} files: {bad_meta[:5]}")
    lengths = collections.Counter(sizes.values())
    r.check(len(lengths) == 1, "equal lengths", f"{next(iter(lengths)):,} samples "
            f"({next(iter(lengths)) / SAMPLE_RATE * 1e3:.0f} ms) in every file", f"lengths {dict(lengths)}")
    dups = [v for v in hashes.values() if len(v) > 1]
    r.check(not dups, "no duplicate recordings", "every file differs", f"{len(dups)} sets of identical files: {dups[:3]}")
    lo, hi = min(a for a, _ in ranges), max(b for _, b in ranges)
    r.add("INFO", "sample range", f"{lo:.0f} to {hi:.0f} (int16 holds -32768 to 32767)")
    r.check(not clipped, "no clipping", "no file pinned at its extreme",
            f"{len(clipped)} files with many samples at their peak: {clipped[:5]}", level="WARN")

    # Silent recordings: far below the median of the same receiver in the same class.
    by = collections.defaultdict(list)
    for (code, _, half), v in rms.items():
        by[(code, half)].append(v)
    quiet = [f"{c}_{h}_{s:02d} ({v:.1f} vs {np.median(by[(c, h)]):.1f})"
             for (c, s, h), v in sorted(rms.items()) if v < 0.2 * np.median(by[(c, h)])]
    r.check(not quiet, "no silent recordings", "every file within 5x of its class's median power",
            f"{len(quiet)} far quieter than their class: {quiet[:5]}", level="WARN")
    r.check(not dead, "no dead stretches", f"no file with over 5% of {BLOCK / SAMPLE_RATE * 1e3:.2f} ms blocks near silent",
            f"{len(dead)} files: {dead[:5]}", level="WARN")
    r.add("INFO", "DC offset", f"median |mean| {np.median(dc):.2f}, max {max(dc):.2f}: removed per event in Stage 2")
    r.add("INFO", "power by class (rms, L / H)", "  ".join(
        f"{c} {np.median(by[(c, 'L')]):.0f}/{np.median(by[(c, 'H')]):.0f}" for c in sorted(CODES)))

    few = {c: n for c, n in per_code.items() if n < FOLDS}
    r.check(not few, f"enough segments for {FOLDS} folds", f"at least {min(per_code.values())} per class",
            f"classes with fewer than {FOLDS}: {few}")
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
