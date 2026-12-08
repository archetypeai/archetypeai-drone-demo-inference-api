#!/usr/bin/env python3
"""Stage 0b: turn the downloaded DroneRF archives into SigMF recordings.

Mendeley serves DroneRF only to a browser (Stage 0a). Put what you downloaded in data/download/:
the "Download All" zip, or the 23 .rar files, in any folders. This finds every .rar (inside the
zip too), reads each CSV out of it without unpacking to disk, and writes
data/raw/<code>/<code>_<L|H>_<segment>.sigmf-data and .sigmf-meta. Each CSV is one row of
10,000,000 signed integers (the receiver's raw ADC counts, 0.25 s at 40 MS/s); the first --samples
of them are kept, as 16-bit integers (SigMF ri16_le).

Needs `bsdtar` (macOS, most Linux) or `unrar` to read RAR.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

SAMPLE_RATE = 40e6
CODES = {
    "00000": ("none", "background", "no drone: background RF activity (WiFi, Bluetooth)"),
    "10000": ("Bebop", "on", "Bebop: on and connected to its controller"),
    "10001": ("Bebop", "hovering", "Bebop: hovering automatically"),
    "10010": ("Bebop", "flying", "Bebop: flying without video"),
    "10011": ("Bebop", "flying+video", "Bebop: flying with video"),
    "10100": ("AR", "on", "AR: on and connected to its controller"),
    "10101": ("AR", "hovering", "AR: hovering automatically"),
    "10110": ("AR", "flying", "AR: flying without video"),
    "10111": ("AR", "flying+video", "AR: flying with video"),
    "11000": ("Phantom", "on", "Phantom: on and connected to its controller"),
}
NAME = re.compile(r"(\d{5})([LH])_?(\d+)\.csv$", re.I)


def tool() -> list[str]:
    if shutil.which("bsdtar"):
        return ["bsdtar"]
    if shutil.which("unrar"):
        return ["unrar"]
    sys.exit("need bsdtar or unrar to read .rar files (macOS has bsdtar; on Linux: apt install libarchive-tools)")


def members(rar: str, t: list[str]) -> list[str]:
    cmd = ["bsdtar", "-tf", rar] if t[0] == "bsdtar" else ["unrar", "lb", rar]
    return [m for m in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()
            if m.lower().endswith(".csv")]


def read_member(rar: str, m: str, t: list[str], n: int) -> np.ndarray:
    """The first n samples of one CSV (one row of 10,000,000 integers), streamed out of the archive."""
    cmd = ["bsdtar", "-xOf", rar, m] if t[0] == "bsdtar" else ["unrar", "p", "-inul", rar, m]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    buf = b""
    while buf.count(b",") <= n:
        chunk = p.stdout.read(1 << 22)
        if not chunk:
            break
        buf += chunk
    p.kill(); p.wait()
    vals = buf.replace(b",", b" ").split()
    if buf.count(b",") > n:
        vals = vals[:n]                  # the last value read may be cut off
    return np.array(vals, dtype=np.float64)


def write(x: np.ndarray, code: str, half: str, seg: int, source: str) -> None:
    assert np.all(x == np.round(x)) and np.abs(x).max() < 2 ** 15, "expected 16-bit integer samples"
    out = f"data/raw/{code}"
    os.makedirs(out, exist_ok=True)
    base = f"{out}/{code}_{half}_{seg:02d}"
    x.astype("<i2").tofile(base + ".sigmf-data")
    drone, mode, desc = CODES[code]
    json.dump({
        "global": {
            "core:datatype": "ri16_le",
            "core:sample_rate": SAMPLE_RATE,
            "core:version": "1.0.0",
            "core:description": f"DroneRF {code}, {desc}; receiver {half} "
                                f"({'lower' if half == 'L' else 'upper'} half of the 2.4 GHz band), segment {seg}.",
            "dronerf:code": code, "dronerf:drone": drone, "dronerf:mode": mode,
            "dronerf:receiver": half, "dronerf:samples_in_source": 10_000_000, "dronerf:segment": seg, "dronerf:source": source,
        },
        "captures": [{"core:sample_start": 0}],
        "annotations": [],
    }, open(base + ".sigmf-meta", "w"), indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=int, default=2_000_000, help="samples kept per file (2,000,000 = 50 ms; all: 10000000)")
    a = ap.parse_args()
    t = tool()
    rars = sorted(glob.glob("data/download/**/*.rar", recursive=True))
    tmp = None
    zips = sorted(glob.glob("data/download/**/*.zip", recursive=True))
    if zips and not rars:
        tmp = tempfile.mkdtemp(dir="data")
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    if n.lower().endswith(".rar"):
                        print(f"  unzipping {os.path.basename(n)}", flush=True)
                        rars.append(zf.extract(n, tmp))
    if not rars:
        sys.exit("no .rar or .zip in data/download/: download DroneRF from Mendeley first (see README, Stage 0a)")
    print(f"{len(rars)} archives, reading with {t[0]}")
    counts = {}
    for rar in rars:
        for m in members(rar, t):
            k = NAME.search(os.path.basename(m))
            if not k:
                print(f"  skipped {m}: name not understood")
                continue
            code, half, seg = k[1], k[2].upper(), int(k[3])
            if os.path.exists(f"data/raw/{code}/{code}_{half}_{seg:02d}.sigmf-meta"):
                counts[code] = counts.get(code, 0) + 1
                continue
            x = read_member(rar, m, t, a.samples)
            write(x, code, half, seg, f"{os.path.basename(rar)}:{m}")
            counts[code] = counts.get(code, 0) + 1
        print(f"  {os.path.basename(rar)}: done", flush=True)
    if tmp:
        shutil.rmtree(tmp)
    print("files per code (L and H together):")
    for c in sorted(counts):
        print(f"  {c}  {CODES[c][2]:48s} {counts[c]}")
    print(f"wrote {sum(counts.values())} recordings to data/raw/")


if __name__ == "__main__":
    main()
