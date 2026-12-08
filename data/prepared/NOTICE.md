# Data notice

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
- From each segment, took 2 windows of 4,096 samples at evenly spaced times, and computed from each
  the array in `waveform_n2.npz` (`embed/embed.py: to_array`): the samples themselves, [2 receivers, 4,096 samples].
- Computed each receiver's level per window: log10 of its rms.
- Labels: the dataset's 5-digit class codes, from its file names; segment ids are `<code>_<segment>`.
- Roles: `test` for each class's last quarter of segments by segment number, `library` for the rest.

Nothing else is included; the raw recordings are not redistributed here.
