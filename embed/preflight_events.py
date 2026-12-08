#!/usr/bin/env python3
"""Stage 2a: check the events Stage 2 would send, against OmegaRF's rules. Read-only, no API key.

    python embed/preflight_events.py            # --input spectrogram --per-segment 4 --batch 16, as Stage 2

Builds the events with the same function Stage 2 uses (embed.build_events), then checks what the
Inference API would refuse (400/413) or what would make a result misleading: values per event
against the token cap, axes against shape, axis kinds and units, bytes against shape and dtype,
finite values, request size and event count, constant events, the dB range, events per class
and per segment, and an estimate of Stage 2's time. Exit status is non-zero only on FAIL.
"""
from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import omegarf_api as api
from embed.embed import FS, SPAN, SPAN_USED, build_events, load_prepared
from report import Report

KINDS = {"TIME", "FREQUENCY", "SPACE", "CHANNEL"}
UNITS = {"", "s", "Hz", "m", "1/m", "m/s", "rad", "Pa", "V", "A", "T", "m/s2", "rad/s", "K", "N", "N*m", "J", "W",
         "S", "S/m", "ohm", "m3/s"}
DTYPES = {"rf32_le": 4, "rf64_le": 8, "ri16_le": 2, "ri8": 1, "cf32_le": 8, "cf64_le": 16, "ci16_le": 4, "ci8": 2}
MAX_BODY = 2 * 1024 * 1024
SECONDS_PER_EVENT = 0.8              # measured on staging, December 2026, 16 events per request


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default="spectrogram", choices=list(SPAN))
    ap.add_argument("--per-segment", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    r = Report(f"Stage 2a: event preflight (--input {a.input} --per-segment {a.per_segment} --batch {a.batch})")
    events, codes, seg_ids = build_events(a.input, a.per_segment)
    if not events:
        r.add("FAIL", "events built", "no recordings in data/raw/: run prep/extract.py")
        return r.finish()
    shapes = collections.Counter(tuple(e["shape"]) for e in events)
    r.add("INFO", "events", f"{len(events)} from {len(set(seg_ids))} segments, shape "
          f"{', '.join(str(list(s)) for s in shapes)}, {SPAN_USED[a.input] / FS * 1e3:.2f} ms of signal each")

    n_values = max(int(np.prod(s)) for s in shapes)
    r.check(n_values <= api.MAX_SAMPLES, "values per event <= token cap",
            f"{n_values:,} of {api.MAX_SAMPLES:,} (2 values a token, 4,096 tokens)",
            f"{n_values:,} > {api.MAX_SAMPLES:,}: the model refuses it (400) unless truncate: true")
    bad_axes = [i for i, e in enumerate(events) if len(e["axes"]) != len(e["shape"])]
    r.check(not bad_axes, "one axis per dimension", "every event", f"{len(bad_axes)} events")
    bad_kind = {(ax.get("kind"), ax.get("unit")) for e in events for ax in e["axes"]
                if ax.get("kind", "CHANNEL") not in KINDS or ax.get("unit", "") not in UNITS
                or ax.get("scale", 1) <= 0}
    r.check(not bad_kind, "axis kinds, units, scales", "; ".join(
        f"{ax.get('kind')}" + (f" {ax['scale']:.4g} {ax['unit']}" if "unit" in ax else "") for ax in events[0]["axes"]),
        f"not accepted: {bad_kind}")
    # The TIME axis must say how much signal the event really covers, or the model reads the wrong time scale.
    covered = {round(float(np.prod([ax["scale"] * n for ax, n in zip(e["axes"], e["shape"]) if ax.get("kind") == "TIME"])), 9)
               for e in events if any(ax.get("kind") == "TIME" for ax in e["axes"])}
    used = {round(SPAN_USED[a.input] / FS, 9)}
    if covered:
        r.check(covered == used, "TIME axis covers the samples used", f"{next(iter(covered)) * 1e3:.4f} ms in every event",
                f"axes say {sorted(c * 1e3 for c in covered)} ms, the event is built from {SPAN_USED[a.input] / FS * 1e3:.4f} ms")
    bad_dtype = {e["dtype"] for e in events if e["dtype"] not in DTYPES}
    r.check(not bad_dtype, "dtype", events[0]["dtype"], f"not accepted: {bad_dtype}")

    arrays, bad_bytes = [], 0
    for e in events:
        raw = base64.b64decode(e["data"])
        if len(raw) != int(np.prod(e["shape"])) * DTYPES[e["dtype"]]:
            bad_bytes += 1
            continue
        arrays.append(np.frombuffer(raw, "<f4" if e["dtype"] == "rf32_le" else "<i2").astype(np.float64))
    r.check(not bad_bytes, "bytes match shape x dtype", "every event", f"{bad_bytes} events")
    nonfinite = sum(not np.isfinite(x).all() for x in arrays)
    r.check(not nonfinite, "finite values", "every value in every event", f"{nonfinite} events with NaN or inf")
    flat = sum(np.std(x) == 0 for x in arrays)
    r.check(not flat, "no constant events", "every event varies", f"{flat} constant events", level="WARN")
    if a.input != "waveform":
        allv = np.concatenate(arrays)
        floor = np.mean(allv <= -29.9)               # 10*log10(1e-3): the floor added before the log
        r.add("PASS" if floor < 0.01 else "WARN", "dB range",
              f"{allv.min():.1f} to {allv.max():.1f} dB, median {np.median(allv):.1f}; "
              f"{floor:.2%} of values at the -30 dB floor")

    batches = [events[i:i + a.batch] for i in range(0, len(events), a.batch)]
    sizes = [len(json.dumps({"model": api.MODEL, "events": b, "readout": "mean"})) for b in batches]
    r.check(a.batch <= api.MAX_EVENTS, "events per request", f"{a.batch} of {api.MAX_EVENTS}",
            f"{a.batch} > {api.MAX_EVENTS}: refused (400)")
    r.check(max(sizes) < MAX_BODY, "request body < 2 MiB", f"largest {max(sizes) / 1e6:.2f} MB of {MAX_BODY / 1e6:.2f}",
            f"largest {max(sizes) / 1e6:.2f} MB: refused before the model (413)")
    if a.batch > 16:
        r.add("WARN", "request time", f"{a.batch} events a request has timed out on staging (504); 16 has not")

    per_code = collections.Counter(codes)
    per_seg = collections.Counter(seg_ids)
    r.check(len(set(per_seg.values())) == 1, "events per segment", f"{a.per_segment} in every segment",
            f"uneven: {collections.Counter(per_seg.values())}")
    r.add("INFO", "events per class", "  ".join(f"{c} {n}" for c, n in sorted(per_code.items())))
    role = load_prepared(a.input, a.per_segment)["role"]
    both = {c for c in per_code if {rr for cc, rr in zip(codes, role) if cc == c} == {"library", "test"}}
    r.check(both == set(per_code), "every class in library and test",
            "  ".join(f"{rr} {int((role == rr).sum())} events" for rr in ("library", "test")),
            f"classes missing a role: {sorted(set(per_code) - both)}")
    mins = len(events) * SECONDS_PER_EVENT / 60
    r.add("INFO", "Stage 2 estimate", f"{len(batches)} requests, about {mins:.0f} min at {SECONDS_PER_EVENT} s an event")
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
