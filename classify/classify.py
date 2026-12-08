#!/usr/bin/env python3
"""Stage 3: answer three questions from OmegaRF embeddings: choose the settings on the library, score the test once.

    python classify/classify.py select      # grouped cross-validation on the library; freezes out/classify/settings.json
    python classify/classify.py test        # the frozen settings, fitted on the library, scored once on the test

  detect  is a drone there?               2 classes: none, drone
  drone   which drone?                    4 classes: none, Bebop, AR, Phantom
  mode    which drone, doing what?       10 classes: the DroneRF codes

The encoder stays frozen; only a small readout is fitted on the embeddings, one per question: a
linear probe (logistic regression) or kNN. Roles come from Stage 1c: test is each class's last
quarter of segments, library the rest. `select` never reads a test event.

Two references get the same readouts, tuned the same way, with no OmegaRF: the very numbers
OmegaRF was sent (the baseline), and each receiver's signal level alone (the classes were
recorded at very different levels; see prep/preflight_data.py).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from embed.embed import load_prepared
from prep.extract import CODES

PAPER = {"detect": 0.997, "drone": 0.845, "mode": 0.468}   # Al-Sa'd et al. 2019: DNN on the spectrum, 10-fold CV over pieces
QUESTIONS = ("detect", "drone", "mode")
READOUTS = [("linear", c) for c in (0.01, 0.1, 1.0, 10.0)] + [("knn", k) for k in (1, 5, 10)]
FOLDS, SEEDS = 5, (0, 1, 2)
SETTINGS = "out/classify/settings.json"
SOURCES = ("OmegaRF", "baseline: raw input", "level only")
COLORS = {"none": "0.55", "Bebop": "tab:blue", "AR": "tab:orange", "Phantom": "tab:green"}


def labels(codes: np.ndarray) -> dict[str, np.ndarray]:
    return {"detect": np.where(codes == "00000", "none", "drone"),
            "drone": np.array([CODES[c][0] for c in codes]),
            "mode": codes}


def model(readout):
    kind, p = readout
    if kind == "linear":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p, max_iter=5000))
    return KNeighborsClassifier(int(p), metric="cosine")


def describe(readout) -> str:
    return f"linear probe C={readout[1]:g}" if readout[0] == "linear" else f"kNN k={int(readout[1])}"


def load_set(tag: str) -> dict:
    """Embeddings and prepared events of one input, aligned: features per source, labels, groups, roles."""
    kind, n = tag.split("_n")
    emb = np.load(f"out/embed/{tag}.npz")
    prep = load_prepared(kind, int(n))
    assert list(emb["segment"]) == list(prep["segment"]), f"{tag}: embeddings and prepared events out of step"
    e = emb["embedding"] / np.linalg.norm(emb["embedding"], axis=1, keepdims=True)
    return {"features": dict(zip(SOURCES, (e, prep["array"].reshape(len(e), -1), prep["level"]))),
            "y": labels(emb["code"]), "codes": emb["code"], "groups": emb["segment"], "role": prep["role"]}


def cv_accuracy(x, y, groups, readout) -> float:
    """Mean accuracy over SEEDS shuffles of FOLDS-fold cross-validation, grouped by segment."""
    accs = []
    for seed in SEEDS:
        pred = np.empty_like(y)
        for tr, te in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(x, y, groups):
            pred[te] = model(readout).fit(x[tr], y[tr]).predict(x[te])
        accs.append(np.mean(pred == y))
    return float(np.mean(accs))


def mean(accs: dict) -> float:
    return float(np.mean([accs[q] for q in QUESTIONS]))


def select() -> None:
    tags = sorted(os.path.basename(p).removesuffix(".npz") for p in glob.glob("out/embed/*.npz"))
    if not tags:
        sys.exit("no out/embed/*.npz: run Stage 2b first")
    print(f"select: library events only, {FOLDS}-fold CV grouped by segment, {len(SEEDS)} shuffles each")
    print(f"  inputs {', '.join(tags)}; readouts {', '.join(describe(r) for r in READOUTS)}")
    table = {}
    for tag in tags:
        d = load_set(tag)
        lib = d["role"] == "library"
        for source, x in d["features"].items():
            for r in READOUTS:
                table[(tag, source, r)] = {q: cv_accuracy(x[lib], d["y"][q][lib], d["groups"][lib], r) for q in QUESTIONS}
        print(f"  {tag}:")
        for source in SOURCES:
            r, a = max(((r, a) for (t, s, r), a in table.items() if t == tag and s == source), key=lambda ra: mean(ra[1]))
            print(f"    {source:20s} best {describe(r):19s}" + "  ".join(f"{q} {a[q]:.1%}" for q in QUESTIONS)
                  + f"   mean {mean(a):.1%}")

    def best(source, tag=None):
        return max(((t, r, a) for (t, s, r), a in table.items() if s == source and (tag is None or t == tag)),
                   key=lambda row: mean(row[2]))

    tag, r, a = best("OmegaRF")
    settings = {"input": tag,
                "rule": f"highest mean accuracy over the three questions; {FOLDS}-fold CV grouped by segment, "
                        f"{len(SEEDS)} shuffles, library events only",
                "readouts": {}}
    for source in SOURCES:
        _, rr, aa = best(source, tag)
        settings["readouts"][source] = {"readout": list(rr), "library_cv": aa}
    settings["selection"] = {f"{t} | {s} | {describe(r)}": a for (t, s, r), a in table.items()}
    os.makedirs("out/classify", exist_ok=True)
    json.dump(settings, open(SETTINGS, "w"), indent=2)
    print(f"chosen and frozen: input {tag}, OmegaRF + {describe(r)} (library CV "
          + ", ".join(f"{q} {a[q]:.1%}" for q in QUESTIONS) + f"); the references tuned the same way -> {SETTINGS}")


def test() -> None:
    if not os.path.exists(SETTINGS):
        sys.exit(f"no {SETTINGS}: run `python classify/classify.py select` first")
    st = json.load(open(SETTINGS))
    tag = st["input"]
    d = load_set(tag)
    lib, tst = d["role"] == "library", d["role"] == "test"
    print(f"test: input {tag}; fitted on {len(set(d['groups'][lib]))} library segments ({lib.sum()} events), "
          f"scored once on {len(set(d['groups'][tst]))} test segments ({tst.sum()} events)")
    print(f"  {'':42s}" + "".join(f"{q:>17s}" for q in QUESTIONS))
    report, preds = {"input": tag, "settings": SETTINGS, "results": {}}, {}
    for source in SOURCES:
        r = tuple(st["readouts"][source]["readout"])
        x = d["features"][source]
        row = {}
        for q in QUESTIONS:
            y = d["y"][q]
            p = model(r).fit(x[lib], y[lib]).predict(x[tst])
            row[q] = {"accuracy": float(np.mean(p == y[tst])), "balanced_accuracy": float(balanced_accuracy_score(y[tst], p))}
            if source == "OmegaRF":
                preds[q] = p
        report["results"][source] = {"readout": describe(r), **row}
        print(f"  {source + ' (' + describe(r) + ')':42s}" + "".join(
            f"{row[q]['accuracy']:>10.1%} ({row[q]['balanced_accuracy']:.0%})" for q in QUESTIONS))
    print(f"  {'DroneRF paper (another protocol)':42s}" + "".join(f"{PAPER[q]:>10.1%}      " for q in QUESTIONS))
    print("  accuracy (balanced accuracy: the mean of per-class recall)")
    report["paper"] = PAPER
    json.dump(report, open("out/classify/test.json", "w"), indent=2)
    plot(d, tst, preds, report, tag)
    print("wrote out/classify/test.json and test.png")


def plot(d, tst, preds, report, tag) -> None:
    fig, ax = plt.subplots(1, 4, figsize=(24, 6), gridspec_kw={"width_ratios": [1.3, 0.6, 0.8, 1.4]})
    e, codes = d["features"]["OmegaRF"], d["codes"]
    xy = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(e)
    markers = {"on": "o", "hovering": "s", "flying": "D", "flying+video": "^", "background": "."}
    for c in sorted(CODES):
        sel = codes == c
        ax[0].scatter(*xy[sel].T, s=12, color=COLORS[CODES[c][0]], marker=markers[CODES[c][1]],
                      label=f"{c} {CODES[c][0]} {CODES[c][1]}")
    ax[0].scatter(*xy[tst].T, s=40, facecolors="none", edgecolors="k", linewidths=0.4, label="test events (circled)")
    ax[0].legend(fontsize=7); ax[0].set_xticks([]); ax[0].set_yticks([])
    ax[0].set_title(f"OmegaRF embeddings of {tag} events (t-SNE)")
    for i, q in enumerate(QUESTIONS, start=1):
        names = {"detect": ["none", "drone"], "drone": list(COLORS), "mode": sorted(CODES)}[q]
        cm = confusion_matrix(d["y"][q][tst], preds[q], labels=names)
        ax[i].imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
        ax[i].set_xticks(range(len(names)), names, rotation=90, fontsize=8)
        ax[i].set_yticks(range(len(names)), names, fontsize=8)
        ax[i].set_xlabel("predicted"); ax[i].set_ylabel("true")
        ax[i].set_title(f"{q}, test: {report['results']['OmegaRF'][q]['accuracy']:.1%} "
                        f"(raw input {report['results']['baseline: raw input'][q]['accuracy']:.1%})", fontsize=10)
    fig.tight_layout()
    fig.savefig("out/classify/test.png", dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["select", "test"])
    {"select": select, "test": test}[ap.parse_args().command]()


if __name__ == "__main__":
    main()
