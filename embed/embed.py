#!/usr/bin/env python3
"""Stage 2b: embed every prepared event with OmegaRF on the Inference API.

A segment is one capture by both receivers at once (L and H). From each, --per-segment events are
cut at evenly spaced times, in one of three forms (--input), each within OmegaRF's 8,192 values:

  waveform     the raw samples: [2 receivers, 4,096 samples] = 0.1 ms. Drone bursts are 0.1-2 ms
               apart, so many events catch none.
  spectrum     what the DroneRF paper's network was given: the magnitude of a 2,048-point FFT, the
               1,024 positive-frequency bins, in dB: [2, 1024]. Like the paper's MATLAB
               (fft(x, 2048) of each 100,000-sample window), the FFT reads only the window's first
               2,048 samples: 0.05 ms.
  spectrogram  power over time and frequency, in dB: [2 receivers, 32 frames, 128 bins] over 9.8 ms
               (each frame the mean power of 48 256-point FFTs: 0.31 ms).

Stage 1c (prep/prepare.py) computes the arrays from data/raw/ into data/prepared/; this reads only
data/prepared/, so it runs on the committed prepared data without the raw download. Every event
carries its physical axes (time step, frequency bin width, units). Results are cached in
out/embed/<input>_n<per-segment>.npz with each event's code and segment.
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import omegarf_api as api

FS = 40e6
FRAMES, NFFT, PER_FRAME = 32, 256, 48     # spectrogram: 32 frames, each the mean of 48 FFTs of 256 samples
SPAN = {"waveform": 4096, "spectrum": 100_000, "spectrogram": FRAMES * PER_FRAME * NFFT}   # samples per event
# Samples each event is built from, which its TIME axis must cover (checked by preflight_events.py).
SPAN_USED = SPAN | {"spectrum": 2048, "spectrogram": FRAMES * (SPAN["spectrogram"] // (FRAMES * NFFT)) * NFFT}


def load(code: str, seg: int) -> np.ndarray:
    """Both receivers of one segment: [2, n] float32, mean removed."""
    x = np.stack([np.fromfile(f"data/raw/{code}/{code}_{h}_{seg:02d}.sigmf-data", dtype="<i2") for h in "LH"])
    x = x.astype(np.float32)
    return x - x.mean(1, keepdims=True)


def spectrum(x: np.ndarray) -> np.ndarray:
    """The DroneRF paper's feature: |FFT| of 2,048 points (the span's first 2,048 samples), positive half, dB."""
    f = np.abs(np.fft.fftshift(np.fft.fft(x, 2048, axis=-1), axes=-1))[..., 1024:]
    return 20 * np.log10(f + 1e-3)


def spectrogram(x: np.ndarray, frames: int = FRAMES, nfft: int = NFFT) -> np.ndarray:
    per = x.shape[1] // (frames * nfft)                     # FFTs averaged per frame
    seg = x[:, : frames * per * nfft].reshape(2, frames, per, nfft)
    p = np.abs(np.fft.rfft(seg * np.hanning(nfft), axis=-1))[..., :nfft // 2] ** 2
    return 10 * np.log10(p.mean(2) + 1e-3)


def to_array(x: np.ndarray, kind: str) -> np.ndarray:
    """The numbers one event carries, from SPAN[kind] samples of both receivers (Stage 1c)."""
    arr = {"waveform": lambda: x, "spectrum": lambda: spectrum(x), "spectrogram": lambda: spectrogram(x)}[kind]()
    return np.ascontiguousarray(arr, dtype="<f4")


def as_event(arr: np.ndarray, kind: str) -> dict:
    """One prepared array as an OmegaRF event: its dtype, shape and physical axes."""
    ch = {"kind": "CHANNEL", "name": "receiver", "coords": [0, 1]}
    extra = {}
    if kind == "waveform":
        axes = [ch, {"kind": "TIME", "unit": "s", "scale": 1 / FS}]
    else:
        extra = {"phys": {"amp_log": "DB", "amp_role": "MAGNITUDE" if kind == "spectrum" else "PSD",
                          "lanes": [{"unit": "", "scale": 1.0}]}}
        if kind == "spectrum":
            axes = [ch, {"kind": "FREQUENCY", "unit": "Hz", "scale": FS / 2048}]
        else:
            axes = [ch, {"kind": "TIME", "unit": "s", "scale": SPAN_USED["spectrogram"] / FRAMES / FS},
                    {"kind": "FREQUENCY", "unit": "Hz", "scale": FS / NFFT}]
    arr = np.ascontiguousarray(arr, dtype="<f4")
    return {"type": "array", "data": base64.b64encode(arr.tobytes()).decode(), "dtype": "rf32_le",
            "shape": list(arr.shape), "axes": axes, **extra}


def event(x: np.ndarray, kind: str) -> dict:
    return as_event(to_array(x, kind), kind)


def segments() -> list[tuple[str, int]]:
    """(code, segment) of every capture in data/raw/, in a fixed order."""
    metas = [json.load(open(p))["global"] for p in glob.glob("data/raw/*/*_L_*.sigmf-meta")]
    return sorted({(m["dronerf:code"], m["dronerf:segment"]) for m in metas})


def prepared_path(kind: str, per_segment: int) -> str:
    return f"data/prepared/{kind}_n{per_segment}.npz"


def load_prepared(kind: str, per_segment: int) -> dict:
    """Stage 1c's file: array, code, segment and level per event. Exits with a hint if it is missing."""
    p = prepared_path(kind, per_segment)
    if not os.path.exists(p):
        sys.exit(f"no {p}: run prep/prepare.py --input {kind} --per-segment {per_segment} (needs data/raw/)")
    return dict(np.load(p))


def build_events(kind: str, per_segment: int) -> tuple[list[dict], list[str], list[str]]:
    """Every event Stage 2b sends, with its code and segment id, from the prepared file."""
    d = load_prepared(kind, per_segment)
    return [as_event(a, kind) for a in d["array"]], list(d["code"]), list(d["segment"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default="spectrogram", choices=list(SPAN))
    ap.add_argument("--per-segment", type=int, default=4, help="events per segment, at evenly spaced times")
    ap.add_argument("--batch", type=int, default=16, help=f"events per request (at most {api.MAX_EVENTS})")
    ap.add_argument("--force", action="store_true", help="embed again even if out/embed/ already holds this input")
    a = ap.parse_args()
    out = f"out/embed/{a.input}_n{a.per_segment}.npz"
    events, codes, seg_ids = build_events(a.input, a.per_segment)
    if os.path.exists(out) and not a.force:
        if list(np.load(out)["segment"]) == seg_ids:
            print(f"kept {out}: already embedded, no API calls made (--force to embed again)")
            return
        sys.exit(f"{out} doesn't match data/prepared/: rerun with --force to embed again")
    print(f"endpoint {api.endpoint()}  model {api.MODEL}")
    shape = events[0]["shape"]
    print(f"{len(set(seg_ids))} segments -> {len(events)} events, input {a.input} {shape} "
          f"({SPAN[a.input] / FS * 1e3:.2f} ms each)")

    t0, embs = time.time(), []
    for i in range(0, len(events), a.batch):
        embs.append(api.embed(events[i:i + a.batch]))
        n = i // a.batch + 1
        if n % 8 == 0 or i + a.batch >= len(events):
            print(f"  {min(i + a.batch, len(events))}/{len(events)} events, {time.time() - t0:.0f} s", flush=True)
    emb = np.concatenate(embs)
    os.makedirs("out/embed", exist_ok=True)
    np.savez(out, embedding=emb, code=np.array(codes), segment=np.array(seg_ids))
    print(f"wrote {out}: {emb.shape}, {(time.time() - t0) / len(events):.2f} s per event")


if __name__ == "__main__":
    main()
