#!/usr/bin/env python3
"""Draw what OmegaRF is given and what it gives back, for the spectrum and spectrogram inputs.

  out/explain/1_signal_to_embedding.png   one segment of four classes, followed through every step:
      raw samples -> spectrum event -> spectrogram event -> the spectrogram's embedding (needs data/raw/)
  out/explain/2_embedding_space.png       every event's embedding, for each input embedded: a 2-D map
      (t-SNE) and how alike the classes' embeddings are on average (cosine similarity)
"""
from __future__ import annotations

import argparse
import base64
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from embed.embed import FS, SPAN, SPAN_USED, event, load
from prep.extract import CODES

EXAMPLES = ["00000", "10011", "10100", "11000"]
COLORS = {"none": "0.55", "Bebop": "tab:blue", "AR": "tab:orange", "Phantom": "tab:green"}


def decoded(e: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(e["data"]), "<f4").reshape(e["shape"])


def name(code: str) -> str:
    d, m = CODES[code][:2]
    return "no drone (background)" if d == "none" else f"{d}, {m}"


def signal_to_embedding(spectrogram_npz: str) -> None:
    d = np.load(spectrogram_npz)
    fig = plt.figure(figsize=(22, 4.2 * len(EXAMPLES)))
    gs = fig.add_gridspec(len(EXAMPLES), 6, width_ratios=[1.5, 1.2, 0.9, 0.9, 0.06, 1.0], wspace=0.35, hspace=0.45)
    for i, code in enumerate(EXAMPLES):
        x = load(code, 0)                                    # [2 receivers, samples], mean removed
        span = SPAN_USED["spectrogram"]
        t = np.arange(span) / FS * 1e3

        ax = fig.add_subplot(gs[i, 0])
        ax.plot(t, x[0, :span], lw=0.3, color="tab:purple", label="receiver L")
        ax.plot(t, x[1, :span], lw=0.3, color="tab:cyan", alpha=0.8, label="receiver H")
        ax.axvspan(0, SPAN_USED["spectrum"] / FS * 1e3, color="red", alpha=0.25, label="spectrum event (0.05 ms)")
        ax.set(xlabel="ms", ylabel="ADC counts", xlim=(0, t[-1]))
        ax.set_title(f"{code}: {name(code)}\n1. raw samples, 9.8 ms (= one spectrogram event)", fontsize=10, loc="left")
        ax.legend(fontsize=7, loc="upper right")

        sp = decoded(event(x[:, :SPAN["spectrum"]], "spectrum"))
        f = np.arange(sp.shape[1]) * FS / 2048 / 1e6
        ax = fig.add_subplot(gs[i, 1])
        ax.plot(f, sp[0], lw=0.6, color="tab:purple", label="L")
        ax.plot(f, sp[1], lw=0.6, color="tab:cyan", label="H")
        ax.set(xlabel="MHz (within each receiver's band)", ylabel="dB", ylim=(-10, 125))
        ax.set_title("2. spectrum event [2, 1024]\npower per frequency, first 0.05 ms only", fontsize=10, loc="left")
        ax.legend(fontsize=7)

        sg = decoded(event(x[:, :SPAN["spectrogram"]], "spectrogram"))
        for j, (half, cmap) in enumerate((("L", "magma"), ("H", "magma"))):
            ax = fig.add_subplot(gs[i, 2 + j])
            im = ax.imshow(sg[j].T, origin="lower", aspect="auto", cmap=cmap, vmin=15, vmax=100,
                           extent=[0, SPAN_USED["spectrogram"] / FS * 1e3, 0, FS / 2e6])
            ax.set(xlabel="ms", ylabel="MHz" if j == 0 else None)
            ax.set_title(("3. spectrogram event [2, 32, 128]\n" if j == 0 else "\n") + f"receiver {half}: 32 frames x 128 bins",
                         fontsize=10, loc="left")
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[i, 4]))
        cb.set_label("dB", fontsize=8)

        idx = int(np.flatnonzero(d["segment"] == f"{code}_00")[0])   # the segment's first event: this same 9.8 ms
        e = d["embedding"][idx] / np.linalg.norm(d["embedding"][idx])
        ax = fig.add_subplot(gs[i, 5])
        lim = np.abs(d["embedding"] / np.linalg.norm(d["embedding"], axis=1, keepdims=True)).max() * 0.6
        ax.imshow(e.reshape(32, 32), cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("4. its OmegaRF embedding\n1,024 numbers, drawn as 32 x 32", fontsize=10, loc="left")
    fig.suptitle("What OmegaRF is given, and what it gives back: one segment of four classes", fontsize=14, y=0.995)
    fig.savefig("out/explain/1_signal_to_embedding.png", dpi=95, bbox_inches="tight")


def embedding_space(files: dict[str, str]) -> None:
    fig, ax = plt.subplots(2, len(files), figsize=(8.5 * len(files), 15), gridspec_kw={"height_ratios": [1.05, 1]},
                           squeeze=False)
    codes_all = sorted(CODES)
    markers = {"on": "o", "hovering": "s", "flying": "D", "flying+video": "^", "background": "."}
    for k, (label, path) in enumerate(files.items()):
        d = np.load(path)
        e = d["embedding"] / np.linalg.norm(d["embedding"], axis=1, keepdims=True)
        codes = d["code"]
        xy = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(e)
        for c in codes_all:
            s = codes == c
            ax[0, k].scatter(*xy[s].T, s=14, color=COLORS[CODES[c][0]], marker=markers[CODES[c][1]],
                             label=f"{c} {name(c)}")
        ax[0, k].set_xticks([]); ax[0, k].set_yticks([])
        ax[0, k].set_title(f"{label}: every event's embedding, as a 2-D map (t-SNE)\n"
                           "close = OmegaRF finds them alike", fontsize=11)
        if k == 0:
            ax[0, k].legend(fontsize=8, loc="best")
        means = np.stack([e[codes == c].mean(0) for c in codes_all])
        means /= np.linalg.norm(means, axis=1, keepdims=True)
        sim = means @ means.T
        im = ax[1, k].imshow(sim, cmap="viridis", vmin=0.6, vmax=1)
        ax[1, k].set_xticks(range(10), [f"{c}\n{name(c)}" for c in codes_all], rotation=90, fontsize=7)
        ax[1, k].set_yticks(range(10), [f"{c} {name(c)}" for c in codes_all], fontsize=7)
        for a in range(10):
            for b in range(10):
                ax[1, k].text(b, a, f"{sim[a, b]:.2f}", ha="center", va="center", fontsize=6,
                              color="white" if sim[a, b] < 0.85 else "black")
        off = sim[~np.eye(10, dtype=bool)]
        ax[1, k].set_title(f"{label}: how alike each class's average embedding is\n"
                           f"(cosine; 1 = same direction). Between classes: min {off.min():.2f}, mean {off.mean():.2f}",
                           fontsize=11)
        fig.colorbar(im, ax=ax[1, k], fraction=0.04)
    fig.tight_layout()
    fig.savefig("out/explain/2_embedding_space.png", dpi=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spectrogram", default="out/embed/spectrogram_n4.npz")
    ap.add_argument("--spectrum", default="out/embed/spectrum_n4.npz")
    a = ap.parse_args()
    os.makedirs("out/explain", exist_ok=True)
    if os.path.isdir("data/raw/00000"):
        signal_to_embedding(a.spectrogram)
        print("wrote out/explain/1_signal_to_embedding.png")
    else:
        print("skipped 1_signal_to_embedding.png: it draws the raw samples, which need data/raw/ (Stages 0a-0b)")
    files = {k: v for k, v in (("spectrum input", a.spectrum), ("spectrogram input", a.spectrogram)) if os.path.exists(v)}
    embedding_space(files)
    print(f"wrote out/explain/2_embedding_space.png ({', '.join(files)})")

if __name__ == "__main__":
    main()
