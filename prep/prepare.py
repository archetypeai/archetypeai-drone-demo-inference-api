#!/usr/bin/env python3
"""Stage 1c: compute every event's numbers from data/raw/ into data/prepared/ (committed).

    python prep/prepare.py            # --input spectrogram --per-segment 4

For each segment, --per-segment windows at evenly spaced times; for each window, the array OmegaRF
will be sent (embed.to_array) and each receiver's level (log10 rms), which Stage 3 uses as a
reference, and its role: test for each class's last quarter of segments by number, library for the
rest. Writes data/prepared/<input>_n<per-segment>.npz (array, code, segment, level, role),
manifest.json and NOTICE.md. Everything after this stage reads only data/prepared/, so the
committed files let anyone run Stages 2a-3 without downloading DroneRF.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from embed.embed import FS, SPAN, SPAN_USED, as_event, load, prepared_path, segments, to_array
from prep.extract import CODES

NOTICE = """# Data notice

The files in this folder are derived from the **DroneRF dataset**:

> Al-Sa'd, Mohammad; Allahham, Mhd Saria; Mohamed, Amr; Al-Ali, Abdulla; Khattab, Tamer; Erbad, Aiman (2019),
> "DroneRF dataset: A dataset of drones for RF-based detection, classification, and identification",
> Mendeley Data, v1, https://doi.org/10.17632/f4c2b4n755.1

licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/. They are licensed under CC BY 4.0 too. The dataset's authors do not
endorse this example.

## Changes made

- Kept the first 2,000,000 samples (50 ms) of each of the 454 CSV files (227 segments x 2 receivers), as 16-bit
  integers, and removed each recording's mean (`prep/extract.py`, `embed/embed.py: load`).
- From each segment, took windows at evenly spaced times, and computed from each window the array OmegaRF is sent
  (`embed/embed.py: to_array`), one file per input:
{files}
- Computed each receiver's level per window: log10 of its rms.
- Labels: the dataset's 5-digit class codes, from its file names; segment ids are `<code>_<segment>`.
- Roles: `test` for each class's last quarter of segments by segment number, `library` for the rest.

Nothing else is included; the raw recordings are not redistributed here.
"""

WHAT = {
    "spectrogram": "the power over time and frequency in dB, [2 receivers, 32 frames, 128 bins], each frame the mean "
                   "of 48 Hann-windowed 256-point FFTs",
    "spectrum": "the magnitude in dB of a 2,048-point FFT of the window's first 2,048 samples, positive half, "
                "[2 receivers, 1,024 bins]",
    "waveform": "the samples themselves, [2 receivers, 4,096 samples]",
}


TEST_FROM = 0.75    # a class's segments numbered from 75% of its count on are the test role


def roles(segs: list[tuple[str, int]]) -> dict[tuple[str, int], str]:
    """test: each class's last quarter of segments by number (assumed to be recording order); library: the rest."""
    n = collections.Counter(code for code, _ in segs)
    return {(c, s): "test" if s >= TEST_FROM * n[c] else "library" for c, s in segs}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default="spectrogram", choices=list(SPAN))
    ap.add_argument("--per-segment", type=int, default=4)
    a = ap.parse_args()
    segs = segments()
    if not segs:
        sys.exit("no recordings in data/raw/: run prep/extract.py (or use the committed data/prepared/)")
    role_of = roles(segs)
    arrays, codes, seg_ids, levels, role = [], [], [], [], []
    for code, s in segs:
        x = load(code, s)
        for start in np.linspace(0, x.shape[1] - SPAN[a.input], a.per_segment).astype(int):
            w = x[:, start:start + SPAN[a.input]]
            arrays.append(to_array(w, a.input))
            levels.append(np.log10(np.sqrt(np.mean(w ** 2, axis=1)) + 1e-3))
            codes.append(code)
            seg_ids.append(f"{code}_{s:02d}")
            role.append(role_of[(code, s)])
    out = prepared_path(a.input, a.per_segment)
    os.makedirs("data/prepared", exist_ok=True)
    np.savez_compressed(out, array=np.stack(arrays), code=np.array(codes), segment=np.array(seg_ids),
                        level=np.array(levels, dtype=np.float32), role=np.array(role))
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()

    mpath = "data/prepared/manifest.json"
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {"files": {}}
    manifest["source"] = "DroneRF, Mendeley Data v1, doi:10.17632/f4c2b4n755.1, CC BY 4.0"
    manifest["files"][os.path.basename(out)] = {
        "input": a.input, "per_segment": a.per_segment, "events": len(arrays), "segments": len(segs),
        "shape": list(arrays[0].shape), "dtype": "float32", "samples_per_event": SPAN_USED[a.input],
        "ms_per_event": round(SPAN_USED[a.input] / FS * 1e3, 4), "sample_rate_hz": FS,
        "event_axes": as_event(arrays[0], a.input)["axes"],
        "events_per_class": dict(sorted(collections.Counter(codes).items())),
        "roles": {r: {"segments": len({g for g, rr in zip(seg_ids, role) if rr == r}), "events": role.count(r),
                      "rule": "each class's last quarter of segments by number" if r == "test" else "the rest"}
                  for r in ("library", "test")},
        "classes": {c: f"{CODES[c][0]}, {CODES[c][1]}" for c in sorted(CODES)},
        "sha256": sha, "made": datetime.date.today().isoformat(),
    }
    json.dump(manifest, open(mpath, "w"), indent=2)
    files = "\n".join(f"  - `{name}`: {m['per_segment']} windows of {m['samples_per_event']:,} samples per segment; "
                      f"{WHAT[m['input']]}" for name, m in sorted(manifest["files"].items()))
    with open("data/prepared/NOTICE.md", "w") as f:
        f.write(NOTICE.format(files=files))
    print(f"wrote {out}: {len(arrays)} events from {len(segs)} segments, {arrays[0].shape}, "
          f"{os.path.getsize(out) / 1e6:.1f} MB; manifest.json, NOTICE.md")
    for r in ("library", "test"):
        segs_r = sorted({g for g, rr in zip(seg_ids, role) if rr == r})
        per = collections.Counter(g.split("_")[0] for g in segs_r)
        print(f"  {r:8s} {len(segs_r):3d} segments, {role.count(r):3d} events   "
              + "  ".join(f"{c} {per[c]}" for c in sorted(per)))


if __name__ == "__main__":
    main()
