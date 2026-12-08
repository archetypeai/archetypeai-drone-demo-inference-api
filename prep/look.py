#!/usr/bin/env python3
"""Stage 1: look at the recordings: counts per class, and a spectrogram of each kind of signal.

A spectrogram shows frequency (up) over time (across), brightness = power. Each row of the figure
is one class, both receivers side by side: the lower (L) and upper (H) half of the 2.4 GHz band.
"""
from __future__ import annotations

import collections
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SHOW = ["00000", "10000", "10011", "10100", "10111", "11000"]


def load(code: str, half: str, seg: int) -> tuple[np.ndarray, dict]:
    base = f"data/raw/{code}/{code}_{half}_{seg:02d}"
    return np.fromfile(base + ".sigmf-data", dtype="<i2").astype(np.float32), json.load(open(base + ".sigmf-meta"))


def spectrogram(x: np.ndarray, nfft: int = 512) -> np.ndarray:
    frames = x[: len(x) // nfft * nfft].reshape(-1, nfft)
    p = np.abs(np.fft.rfft(frames * np.hanning(nfft), axis=1)) ** 2
    return 10 * np.log10(p.T + 1e-3)


def main():
    metas = [json.load(open(p))["global"] for p in glob.glob("data/raw/*/*.sigmf-meta")]
    if not metas:
        raise SystemExit("no recordings in data/raw/: run prep/extract.py first")
    seg = collections.Counter((m["dronerf:code"], m["dronerf:segment"]) for m in metas)
    per = collections.Counter(c for c, _ in seg)
    print(f"{len(metas)} recordings = {len(seg)} segments x 2 receivers; "
          f"{metas[0]['core:sample_rate'] / 1e6:.0f} MS/s, {metas[0]['core:datatype']}")
    for c in sorted(per):
        m = next(m for m in metas if m["dronerf:code"] == c)
        print(f"  {c}  {m['dronerf:drone']:8s} {m['dronerf:mode']:13s} {per[c]:3d} segments")

    fig, ax = plt.subplots(len(SHOW), 2, figsize=(14, 2.3 * len(SHOW)), sharex=True)
    for i, code in enumerate(SHOW):
        for j, half in enumerate("LH"):
            x, meta = load(code, half, 0)
            fs = meta["global"]["core:sample_rate"]
            x = x[: int(0.01 * fs)]                       # the first 10 ms
            s = spectrogram(x - x.mean())
            ax[i, j].imshow(s, aspect="auto", origin="lower", cmap="magma",
                            extent=[0, len(x) / fs * 1e3, 0, fs / 2e6], vmin=np.percentile(s, 5), vmax=np.percentile(s, 99.5))
            g = meta["global"]
            ax[i, j].set_title(f"{code} {g['dronerf:drone']} {g['dronerf:mode']}, receiver {half}", fontsize=9)
            ax[i, j].set_ylabel("MHz")
    for j in range(2):
        ax[-1, j].set_xlabel("ms")
    fig.tight_layout()
    os.makedirs("out/inspect", exist_ok=True)
    fig.savefig("out/inspect/spectrograms.png", dpi=110)
    print("wrote out/inspect/spectrograms.png")


if __name__ == "__main__":
    main()
