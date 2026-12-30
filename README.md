# OmegaRF quickstart: is a drone there, which one, doing what? (DroneRF)

## TL;DR

- **What:** listen to the 2.4 GHz band and answer three questions, from easy to hard: **is a drone there?** (2
  classes), **which drone?** (none, Bebop, AR, Phantom), **which drone, doing what?** (10 classes: on, hovering,
  flying, flying with video). Each 10 ms of signal is embedded by **OmegaRF 1.0** on the **Inference API**
  (`newton-omegarf:1.0-large`), and a small classifier on the embeddings answers. The model is never trained or
  fine-tuned: **one set of embeddings serves all three questions**; only the small classifier changes.
- **The test is honest:** each class's last quarter of captures is the **test**, scored **once**. Every setting
  (input, classifier) is chosen beforehand on the rest, the **library**, and frozen. Two references get the same
  classifiers, tuned the same way, with no OmegaRF: a **baseline** on the very numbers OmegaRF was sent, and **signal
  level alone** (the classes were recorded at very different levels). The **DroneRF paper's own networks** are the
  third.
- **Result (test, scored once):** OmegaRF **100%** / **78.7%** / **53.2%** on the three questions, against 100% /
  74.1% / 43.5% for the same numbers without OmegaRF and 82.9% / 54.2% / 28.2% for signal level alone. See
  [Results](#results).
- **Checked before it runs:** two read-only preflights, no API key needed: the data after extraction (Stage 1b) and
  every event against OmegaRF's rules before it is sent (Stage 2a).
- **One API call, no lifecycle:** `POST /api/inference/signals/embeddings`. No project, blueprint, package, deployment or
  upload.
- **Data:** [DroneRF](https://data.mendeley.com/datasets/f4c2b4n755/1) (Qatar University), CC BY 4.0: three
  consumer drones and background WiFi/Bluetooth, recorded by two receivers covering the 2.4 GHz band. **The prepared
  events are committed** (`data/prepared/`, 35 MB), so you can skip the 4 GB download and start at Stage 2a.

| Stage | What happens |
|---|---|
| 0a | download DroneRF in a browser (4.0 GB zip) |
| 0b | read the 454 CSV files out of the archives, write SigMF |
| 1a | look at them: counts per class, spectrograms |
| 1b | **data preflight**: counts, pairing, lengths, duplicates, silence, levels |
| 1c | **prepare** every event's numbers and its role (library or test) into `data/prepared/` (committed) |
| 2a | **event preflight**: every event against OmegaRF's rules, before any API call |
| 2b | **embed** 908 events with OmegaRF (4 per segment, 9.8 ms each) |
| 3a | **select** on the library: input and classifier, by grouped cross-validation; freeze them |
| 3b | **test**, once: the frozen settings on the test captures, against two references and the paper |
| 3c | optional: figures, from raw signal to embedding, and the embedding space |

## The scenario

- **A site wants to know about drones nearby.** Consumer drones and their
  controllers talk on the 2.4 GHz band, so two receivers listen to it, one per half of the band.
- **Three questions, from the same signal:** **is a drone there?** (raise an alert), **which drone?** (which make,
  which response), and **which drone, doing what?** (merely switched on, hovering, flying, or flying while sending
  video back).
- **Nothing about drones is trained into OmegaRF.** It embeds 10 ms of the band at a time. A few labelled captures per
  class fit a small classifier on those embeddings, one per question, in seconds on a laptop. A new drone or a new
  question means new labelled captures and a new small classifier, never a new model.
- **We report how it does on captures it has never seen,** against three references: the same classifier on the very
  numbers OmegaRF was sent, the same classifier on signal level alone, and the DroneRF paper's own networks.

### The drones, and what they're doing

DroneRF recorded three consumer drones, each with its own controller, and the band with no drone at all (background
WiFi and Bluetooth). Each class has a 5-digit code:

| Code | Drone | Mode | Segments |
|---|---|---|---|
| `00000` | none | background RF: WiFi, Bluetooth | 41 |
| `10000` / `10001` / `10010` / `10011` | Parrot Bebop | on and connected / hovering / flying / flying with video | 21 each |
| `10100` / `10101` / `10110` / `10111` | Parrot AR | on and connected / hovering / flying / flying with video | 21, 21, 21, 18 |
| `11000` | DJI Phantom | on and connected | 21 |

The questions group the same codes three ways: **detect** (`00000` against the rest, 2 classes), **drone** (none,
Bebop, AR, Phantom: 4), **mode** (all 10).

### The captures, and how they are split

- **One segment is one capture:** both receivers at once, 0.25 s each in the source files; the first 50 ms are kept
  (Stage 0b). 227 segments, 454 recordings.
- **One event is 9.8 ms of a segment,** as a spectrogram. Each segment gives 4, at evenly spaced times: 908 events.
- **Two roles, by time.** **test**: each class's last quarter of segments by segment number, as a system deployed
  after a recording session would meet them: 54 segments (10 background, 5 per drone mode, 4 for `10111`), 216
  events. **library**: the rest, 173 segments, 692 events. The roles are fixed in Stage 1c and written into
  `data/prepared/`. This assumes segment numbers follow recording order; the dataset does not say.
- **The segment is the unit no two sides share.** A segment's 4 events are always on the same side, in both stages:
- **Choosing (Stage 3a) uses the library only.** 5-fold cross-validation grouped by segment, 3 shuffles, compares
  inputs and classifier settings; the best is frozen in `out/classify/settings.json`. The references are tuned the same
  way, on the same library.
- **Testing (Stage 3b) is once.** The frozen settings are fitted on the whole library and scored on the test. Nothing
  is chosen after seeing it. With 54 test segments, one segment is ~2 points, so the library's cross-validation
  numbers are the steadier estimate and the test is the check that they hold on later captures.
- **No delivery role.** AURSAD-style quickstarts also keep a delivery role for batch agents run later; here the test
  is already the later captures, and the Inference API has no batch run to rehearse.
- **Why this differs from the paper's numbers:** the DroneRF paper cut each segment into 100,000-sample pieces and
  cross-validated over the pieces, so pieces of the same capture can sit in training and in test. That is an easier
  test than ours, so its numbers are a reference, not a like-for-like comparison.
- **What a split cannot remove:** each class was most likely recorded in one sitting, so a class's segments would
  share its conditions (distance, gain, surroundings), and the classes were recorded at very different levels
  (Stage 1b). The level-only reference shows how far such conditions go on their
  own; a deployment with other sites and distances would need captures from them.

## New to RF data? Two minutes of background

- **A radio recording is a list of samples.** A receiver measures the voltage at its antenna many times a second (here
  40 million times: the *sample rate*, 40 MS/s). DroneRF stores each measurement as a whole number, the receiver's raw
  converter output (roughly -800 to +800). One file is 10,000,000 of them: 0.25 s.
- **Two receivers, one band.** Drones and their controllers talk on the 2.4 GHz band, the same as WiFi. Each receiver
  covers half of it: **L** the lower half, **H** the upper. A *segment* is one capture by both at once: `10011_L_05` and
  `10011_H_05` are the same moment.
- **A spectrogram** shows that signal as an image: frequency up, time across, brightness = power. `prep/look.py` draws
  one per class: background is a haze of WiFi; the Bebop and AR send wide bright **bursts** of 0.1-2 ms with gaps of
  several ms; the Phantom hops in narrow slots at the band edge.
- **SigMF** is the standard file format for recordings, two files each:
  - `<name>.sigmf-data`: the raw samples, nothing else. Here `ri16_le`: real, 16-bit signed integers, little-endian.
    `np.fromfile(path, dtype="<i2")` reads it.
  - `<name>.sigmf-meta`: JSON saying how to read it (datatype, sample rate) plus what it is (drone, mode, receiver,
    segment).
- **The class codes** come from the dataset: 5 digits. `00000` is no drone. Otherwise the first digit is 1, the next
  two say the drone (`00` Bebop, `01` AR, `10` Phantom) and the last two the mode (`00` on and connected to its
  controller, `01` hovering, `10` flying, `11` flying with video). The Phantom was recorded in mode `00` only.
- **What OmegaRF takes:** one *event* is an array of numbers with **labelled axes**: which axis is time, frequency or
  channel, its unit and its step. The model reads them as physical quantities, so the same model takes a waveform, a
  spectrum or a spectrogram. It returns one 1,024-number vector (an *embedding*) per event.

### Why a spectrogram, and not the raw waveform

OmegaRF takes at most **8,192 values per event**, counting every channel. Raw samples from both receivers would be
`[2, 4096]`: **0.1 ms**, shorter than the gaps between a drone's bursts, so many events would hold no drone at all.
A spectrogram fits **9.8 ms** into the same budget: `[2 receivers, 32 time frames, 128 frequency bins]`, each frame the
mean power of 48 FFTs of 256 samples (0.31 ms), each bin 156 kHz wide. That is long enough to catch bursts, and fine
enough to see their shape. Stage 2b can also send the waveform, or the DroneRF paper's own input, to compare: a
1,024-bin spectrum which, as in the paper's MATLAB (`fft(x, 2048)` of each 100,000-sample window), is computed from
only the first 2,048 samples of the window: 0.05 ms.

## Setup

```sh
git clone https://github.com/archetypeai/archetypeai-drone-demo-inference-api.git
cd archetypeai-drone-demo-inference-api

uv venv .venv && uv pip install -p .venv -r requirements.txt    # or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate          # every command below assumes the venv is active
cp .env.example .env               # then fill in ATAI_API_KEY
```

- **A variable already exported in your shell wins over `.env`.** If Stage 2b answers `403 org_trial_expired` or `401`,
  check `env | grep ATAI`: a key meant for another deployment is set in the shell. `unset ATAI_API_KEY
  ATAI_API_ENDPOINT`, or run `env -u ATAI_API_KEY -u ATAI_API_ENDPOINT python ...`. Stage 2b prints the endpoint it uses
  first.
- **Only Stage 2b needs a key.** Everything else runs offline.
- **Free trial:** OmegaRF (`newton-omegarf:1.0-large`) is also served on the free trial. Use a free-trial key with
  `ATAI_API_ENDPOINT=https://try.archetypeai.app/api`. The free trial is performance-limited:
  measured at about 25 s per 8-event request, so Stage 2b takes much longer than on production.
- **Reading RAR** needs `bsdtar` (built into macOS; on Linux `apt install libarchive-tools`) or `unrar`. Only
  Stage 0b reads RAR.

**Shortcut:** the prepared events are committed in `data/prepared/`. To skip the download and Stages 0a-1c, start at
Stage 2a. Everything from Stage 2a on reads only `data/prepared/`; only Stage 1's plots and the first explanation
figure need the raw recordings.

## The stages

Every script runs from the repo root and is safe to rerun: Stage 0b keeps recordings it already wrote, Stage 2b keeps an
embedding set it already made (`out/embed/<input>_n<per-segment>.npz`). Move `out/` aside to start again.

### Stage 0a: download, in a browser

Mendeley serves DroneRF's files only to a browser: a script gets a "Just a moment..." page (HTTP 403). So:

1. Open [data.mendeley.com/datasets/f4c2b4n755/1](https://data.mendeley.com/datasets/f4c2b4n755/1).
2. **Download All** (`f4c2b4n755-1.zip`, 4.0 GB: 23 `.rar` archives in four folders).
3. Put it in `data/download/`. Single `.rar` files work too, in any folders under it.

### Stage 0b: extract

```sh
python prep/extract.py                     # --samples 2000000 (default, 50 ms); 10000000 for all 0.25 s
```

Finds every `.rar` (unzipping the zip to a temporary folder first), streams each CSV out of its archive without
unpacking it to disk, keeps the first `--samples` values, and writes `data/raw/<code>/<code>_<L|H>_<segment>` as a
SigMF pair. Each CSV is one row of 10,000,000 integers; the script checks they fit 16 bits.

**Expect:** a line per archive, then the files per code (82 for `00000`, 42 for each other code, 36 for `10111`), and
`wrote 454 recordings to data/raw/`. 1.7 GB on disk.

### Stage 1a: look at the data

```sh
python prep/look.py
```

**Expect:** `454 recordings = 227 segments x 2 receivers; 40 MS/s, ri16_le`, then the segments per class: 41 background,
21 for each drone mode except AR flying with video (18). Draws `out/inspect/spectrograms.png`: the first 10 ms of one
segment of six classes, both receivers.

### Stage 1b: check the data

```sh
python prep/preflight_data.py
```

Read-only, on what Stage 0b wrote. FAIL stops you (non-zero exit); WARN is a property of the data worth knowing.
- **Structure:** segments per class against the dataset's paper (227: 41 background, 21 per drone mode, 18 for
  `10111`); both receivers for every segment; each file in its code's folder; datatype and sample rate in every
  `.sigmf-meta`; every file the same length; no two files identical.
- **Signal:** the sample range, clipping, recordings far quieter than their class, dead stretches, DC offset.
- **Levels per class:** printed as INFO. Background is at an rms of ~3 on both receivers; the drones are at 60-700 on
  the lower one. **A classifier can tell much from loudness alone,** which is why Stage 3 reports a level-only reference.
- **Split:** at least 5 segments per class, for Stage 3a's 5-fold split.

**Expect:**

```
  PASS  segments per class                 227 segments, as in the paper
  ...
  WARN  no silent recordings               4 far quieter than their class: ['10000_L_01 (105.9 vs 686.2)', '10000_L_10 (2.9 vs 686.2)', ...]
  WARN  no dead stretches                  14 files: ['10000_L_20', '10100_L_02', '10111_L_03', '10111_L_05', '11000_L_02']
  ...
  8 PASS, 2 WARN, 0 FAIL, 3 INFO
```

The WARNs are real and are kept: `10000_L_10` is labelled Bebop but is as quiet as background on that receiver (the
drone is not heard there in that capture), and the drones transmit in bursts, so some 0.25 ms stretches are silent.

### Stage 1c: prepare the events

```sh
python prep/prepare.py                     # --input spectrogram (default) | spectrum | waveform; --per-segment 4
```

Computes, from `data/raw/`, the numbers of every event Stage 2b will send, and writes them to
`data/prepared/spectrogram_n4.npz` with each event's class code, segment id and each receiver's level (log rms, for
Stage 3's level-only reference). Also writes `manifest.json` (shape, axes, counts, sha256) and `NOTICE.md` (the
attribution and every change made to the data). This is the only stage after 0b that reads `data/raw/`.

It also gives each event its **role**: `test` for each class's last quarter of segments by number, `library` for the
rest (see [The captures, and how they are split](#the-captures-and-how-they-are-split)).

**Expect:**

```
wrote data/prepared/spectrogram_n4.npz: 908 events from 227 segments, (2, 32, 128), 25.2 MB; manifest.json, NOTICE.md
  library  173 segments, 692 events   00000 31  10000 16  10001 16  ...  10111 14  11000 16
  test      54 segments, 216 events   00000 10  10000 5  10001 5  ...  10111 4  11000 5
```

The other inputs are prepared the same way, for Stage 3a to compare (committed too):
`python prep/prepare.py --input spectrum` (6.4 MB) and `python prep/prepare.py --input waveform --per-segment 2`
(3.3 MB).

### Stage 2a: check the events

```sh
python embed/preflight_events.py           # the same --input, --per-segment and --batch as Stage 2b
```

Builds the events from `data/prepared/` with the same function Stage 2b uses, and checks, without calling the API, what the Inference API
would refuse or what would quietly mislead the model:
- **Refused by the API:** values per event over the token cap (8,192), an `axes` list of another length than `shape`,
  an axis kind or unit it doesn't know, a non-positive scale, bytes that don't match `shape` × `dtype`, NaN or inf,
  more than 32 events or over 2 MiB a request.
- **Accepted, but wrong:** a TIME axis that doesn't cover the samples the event was built from (the model would read
  the wrong time scale), constant events, values at the dB floor, segments with uneven event counts.
- **Roles:** every class has events in both the library and the test.
- **INFO:** events per class, and how many requests Stage 2b will make.

**Expect:** `13 PASS, 0 WARN, 0 FAIL, 3 INFO`. `--batch 40` shows a FAIL (over 32 events a request) and a WARN (a
request that large has timed out).

### Stage 2b: embed

```sh
python embed/embed.py                      # --input spectrogram (default) | spectrum | waveform; --per-segment 4
```

- **Events:** `--per-segment` of them per segment, at evenly spaced times over its 50 ms. 227 segments × 4 = 908.
- **Spectrogram event:** `dtype` `rf32_le`, `shape` `[2, 32, 128]`, axes `CHANNEL` (the receivers), `TIME` (`unit`
  `s`, `scale` 0.3072 ms) and `FREQUENCY` (`unit` `Hz`, `scale` 156.25 kHz), values in dB (`phys.amp_log` `DB`,
  `amp_role` `PSD`).
- **Requests:** 8 events each, one at a time. A request has about a minute: 16 events took most of it, and two requests
  at once ran out of it (`504 query_timeout`).

**Expect:** `227 segments -> 908 events, input spectrogram [2, 32, 128] (9.83 ms each)`, then `wrote
out/embed/spectrogram_n4.npz: (908, 1024)`. Both roles are embedded; labels and roles are
never sent.

**Run again**, it keeps the embeddings in `out/embed/` (`kept out/embed/spectrogram_n4.npz: already embedded, no API
calls made`) as long as they match `data/prepared/`; `--force` embeds again.

**Optional, to compare inputs in Stage 3a:** `python embed/embed.py --input spectrum` and
`python embed/embed.py --input waveform --per-segment 2 --batch 2` (about three times the cost an event, so fewer a request). Stage 3a compares whichever
inputs are embedded; with the spectrogram alone it chooses only the classifier.

### Stage 3a: select, on the library

```sh
python classify/classify.py select
```

- **Questions:** `detect` (none / drone), `drone` (none, Bebop, AR, Phantom), `mode` (the 10 codes). The same
  embeddings answer all three; one small classifier is fitted per question.
- **Candidates:** every embedded input (spectrogram, spectrum, waveform) × a **linear probe** (logistic regression,
  C 0.01, 0.1, 1, 10) or **kNN** (cosine, k 1, 5, 10).
- **Scoring:** library events only. 5-fold cross-validation **grouped by segment** (a segment's 4 events are always in
  the same fold), stratified by class, repeated over 3 shuffles. The winner has the highest mean accuracy over the
  three questions.
- **References, chosen the same way:** the **raw input** (the very numbers OmegaRF was sent, flattened; OmegaRF has to
  add something to them to beat it) and **level only** (two numbers per event, each receiver's log rms: how much the
  recording levels answer by themselves, Stage 1b). Each gets its best readout on the same library.
- **Writes** `out/classify/settings.json`: the frozen input and readouts, and every candidate's library score.

**Expect** (with all three inputs embedded):

```
  spectrogram_n4:
    OmegaRF              best linear probe C=1   detect 98.6%  drone 82.9%  mode 49.7%   mean 77.1%
    baseline: raw input  best linear probe C=0.01detect 98.6%  drone 76.7%  mode 43.4%   mean 72.9%
    level only           best kNN k=10           detect 83.6%  drone 54.8%  mode 27.2%   mean 55.2%
  spectrum_n4:
    OmegaRF              best linear probe C=0.1 detect 84.8%  drone 49.8%  mode 25.5%   mean 53.4%
    ...
  waveform_n2:
    OmegaRF              best linear probe C=0.1 detect 86.5%  drone 70.8%  mode 36.4%   mean 64.6%
    ...
chosen and frozen: input spectrogram_n4, OmegaRF + linear probe C=1 (library CV detect 98.6%, drone 82.9%, mode 49.7%); ...
```

### Stage 3b: test, once

```sh
python classify/classify.py test
```

Fits the frozen settings on all 692 library events and scores the 216 test events, for OmegaRF and both references.
Reported as accuracy, with balanced accuracy (the mean of per-class recall) in brackets, since background has twice the
segments of any drone mode. **Writes** `out/classify/test.json` and `out/classify/test.png`: the embeddings in 2-D
(t-SNE), coloured by drone and shaped by mode, test events circled, and the three confusion matrices on the test.

**Expect:**

```
test: input spectrogram_n4; fitted on 173 library segments (692 events), scored once on 54 test segments (216 events)
                                                       detect            drone             mode
  OmegaRF (linear probe C=1)                    100.0% (100%)     78.7% (83%)     53.2% (48%)
  baseline: raw input (linear probe C=0.01)     100.0% (100%)     74.1% (77%)     43.5% (38%)
  level only (kNN k=10)                          82.9% (58%)     54.2% (50%)     28.2% (24%)
  DroneRF paper (another protocol)               99.7%           84.5%           46.8%
```

### Stage 3c (optional): figures

```sh
python classify/explain.py
```

- `out/explain/1_signal_to_embedding.png`: one segment of four classes, followed through every step: raw samples, the
  spectrum event, the spectrogram event, and its 1,024-number embedding. Needs `data/raw/`; skipped without it.
- `out/explain/2_embedding_space.png`: every event's embedding, for each embedded input, as a 2-D map, and how alike
  the classes' average embeddings are. With the spectrum input the classes overlap (cosine 0.96-1.00 between class
  averages); with the spectrogram they separate (0.78-1.00).

## Results

December 2026, `newton-omegarf:1.0-large`, spectrogram input, linear probe.

| | detect (2) | drone (4) | mode (10) |
|---|---|---|---|
| **OmegaRF, test (scored once, 54 segments)** | **100%** | **78.7%** | **53.2%** |
| raw input, no OmegaRF, test | 100% | 74.1% | 43.5% |
| level only, test | 82.9% | 54.2% | 28.2% |
| OmegaRF, library cross-validation (Stage 3a) | 98.6% | 82.9% | 49.7% |
| raw input, library cross-validation | 98.6% | 76.7% | 43.4% |
| DroneRF paper's networks (another protocol) | 99.7% | 84.5% | 46.8% |
| always the most common class | 82% | 37% | 18% |

Reading it:
- **Is a drone there?** Solved by every model that sees the spectrum: 99-100%. Signal level alone gets 83%, barely above
  always answering "drone".
- **OmegaRF adds about 5-10 points on the harder questions**, over the very same numbers without it: drone +4.6 and
  mode +9.7 on the test, +6.2 and +6.3 on the library. It is ahead in both stages, on every question beyond detection.
- **Against the paper:** a few points below on which drone, above on which mode, with a stricter split (the paper's pieces of
  one capture could be on both sides) and a classifier fitted in seconds on a frozen model.
- **What each mode looks like:** Bebop's four modes are the hardest to tell apart (Stage 3c: their average embeddings
  are 0.98-1.00 alike); Phantom, background and AR flying with video are the easiest.
- **Input matters more than readout:** the spectrogram beats the paper's spectrum by ~24 points of mean library
  accuracy, because that spectrum sees 0.05 ms and usually misses the bursts. On the raw waveform OmegaRF adds the
  most over its baseline (mean 64.6% against 52.9%), but 0.1 ms is still too short to beat 9.8 ms of spectrogram.
- **The sample is small:** 54 test segments, so one segment is ~2 points; read the test as a check that the library's
  numbers hold, not as a precise figure.

## What OmegaRF takes, and how it differs from Omega

| | **Omega 1.5** (`omega-embedding`) | **OmegaRF 1.0** (`newton-omegarf:1.0-large`) |
|---|---|---|
| Route | `POST /api/inference/query` | `POST /api/inference/signals/embeddings` |
| Input | windows of real-valued sensor channels | `events[]`: one array each, real or complex, any number of **labelled axes** (TIME, FREQUENCY, CHANNEL, SPACE) |
| Context | none | units and steps of every axis, centre frequency, bandwidth, amplitude scale (dB, PSD), physical medium |
| Size | a window of 16 to 1,024 rows | up to **8,192 values** an event, all channels counted (2 per token, 4,096 tokens); more is refused unless `truncate: true` |
| Per request | — | up to 32 events, 2 MiB body |
| Output | 768 numbers per channel | **1,024 numbers per event**; `readout` `mean` (default), `attn_pool` or chosen layers of its 24 |

## Repo layout

| Path | What it is |
|---|---|
| `omegarf_api.py` | `.env` and the call, on the official [`archetypeai`](https://github.com/archetypeai/python-client) client: `embed()` with retries |
| `prep/extract.py` | Stage 0b: archives → SigMF; the class codes |
| `prep/look.py` | Stage 1a: counts and spectrograms |
| `prep/preflight_data.py` | Stage 1b: the data checks |
| `prep/prepare.py` | Stage 1c: every event's numbers, from `data/raw/` to `data/prepared/` |
| `embed/preflight_events.py` | Stage 2a: the event checks, against OmegaRF's rules |
| `embed/embed.py` | the event forms (`to_array`, `as_event`, `build_events`, shared by 1c, 2a and 3); Stage 2b: embed, cache |
| `report.py` | PASS / WARN / FAIL / INFO lines for the preflights |
| `classify/classify.py` | Stage 3a `select` (library, grouped CV, frozen settings) and 3b `test` (once), with the two references |
| `classify/explain.py` | Stage 3c: one segment from raw signal to embedding; the embedding space per input |
| `data/prepared/` | Stage 1c's output, for each input: events, labels, roles, levels; `manifest.json`, `NOTICE.md` (committed) |
| `data/download/`, `data/raw/`, `out/` | the download, the recordings, this run's outputs (not committed) |

## Licence

The code is licensed under the [Apache License 2.0](LICENSE). The data in `data/prepared/` is derived from DroneRF and
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), like the dataset; see
[data/prepared/NOTICE.md](data/prepared/NOTICE.md) for the attribution and every change made. The raw recordings are
not redistributed: Stage 0 fetches them from their source.

## Data attribution

DroneRF dataset: A dataset of drones for RF-based detection, classification, and identification, by Mohammad Al-Sa'd,
Mhd Saria Allahham, Amr Mohamed, Abdulla Al-Ali, Tamer Khattab and Aiman Erbad (Qatar University), Mendeley Data, v1,
[doi:10.17632/f4c2b4n755.1](https://doi.org/10.17632/f4c2b4n755.1), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reference results are from M. Al-Sa'd et al., "RF-based
drone detection and identification using deep learning approaches: an initiative towards a large open source drone
database," Future Generation Computer Systems 100 (2019) 86-97,
[doi:10.1016/j.future.2019.05.007](https://doi.org/10.1016/j.future.2019.05.007).
