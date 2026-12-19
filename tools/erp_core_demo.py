# /// script
# requires-python = ">=3.11"
# dependencies = ["mne>=1.9,<2", "pybv==0.7.6", "scipy"]
# ///
"""Prepare ERP CORE P3 (active visual oddball) participant 001 for CyberEther, with Rare and Frequent markers.

ERP CORE: Kappenman, Farrens, Zhang, Stewart & Luck (2021), NeuroImage 225, 117465,
https://doi.org/10.1016/j.neuroimage.2020.117465. Data: https://osf.io/thsqg/ (CC BY-SA 4.0).
The steps follow the first ERP CORE P3 script (1_Import_Raw_EEG_Shift_DS_Reref_Hpfilt.m), without the
downsampling: stimulus codes shifted 26 ms later for the monitor delay, EEG referenced to the average of
P9 and P10, bipolar HEOG and VEOG, and a 0.1 Hz high-pass that removes the BioSemi DC offsets.
"""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import mne
import numpy as np
import pybv
from scipy.signal import butter, sosfiltfilt

root = Path(__file__).resolve().parents[1]
out = root / "recordings" / "erp-core-p3"
out.mkdir(parents=True, exist_ok=True)
stem = "sub-001_task-P3"
# OSF download links and the SHA-256 values OSF lists for the BIDS-compatible P3 files.
sources = {
    f"{stem}_eeg.set": ("https://osf.io/download/kz9vd/",
                        "1c1ee859ce73966f62f6f92e9375b46798c8c2a9c88855945807e85b24f37645"),
    f"{stem}_eeg.fdt": ("https://osf.io/download/cxz4j/",
                        "ada79544e26cef9331d6dd8490d13adc7c16b3f3311f0b9a3a188b203b4a6b43"),
    f"{stem}_events.tsv": ("https://osf.io/download/tsv5p/",
                           "88e62c87fff245c5375db4cbbe6d2129fbc95b7fd3e0f3d040d0f5c78d31a620"),
}


def fetch(name, url, digest):
    path = out / name
    if not path.exists():
        partial = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=60) as response, partial.open("wb") as file:
            while chunk := response.read(1 << 20):
                file.write(chunk)
        partial.replace(path)
    sha = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise ValueError(f"{name} checksum differs from the verified OSF file.")
    return path


paths = {name: fetch(name, url, digest) for name, (url, digest) in sources.items()}
raw = mne.io.read_raw_eeglab(paths[f"{stem}_eeg.set"], preload=True, verbose="error")
sfreq = raw.info["sfreq"]
scalp = ["FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7", "PO3", "O1", "Oz", "Pz", "CPz",
         "FP2", "Fz", "F4", "F8", "FC4", "FCz", "Cz", "C4", "C6", "P4", "P8", "P10", "PO8", "PO4", "O2"]
if sfreq != 1024 or raw.ch_names != scalp + ["HEOG_left", "HEOG_right", "VEOG_lower"]:
    raise ValueError(f"Unexpected recording layout: {sfreq:g} Hz, {raw.ch_names}")

# Events: the BIDS events.tsv, checked against the codes stored in the EEGLAB file.
rows = [line.split("\t") for line in paths[f"{stem}_events.tsv"].read_text().splitlines()]
header, rows = rows[0], rows[1:]
samples = np.array([int(r[header.index("sample")]) for r in rows])
codes = np.array([int(r[header.index("value")]) for r in rows])
stored = raw.annotations
if not (np.array_equal(codes, [int(d) for d in stored.description]) and
        np.allclose(samples / sfreq, stored.onset, atol=1.5 / sfreq)):
    raise ValueError("events.tsv differs from the events in the EEGLAB file.")
stimulus = codes < 100
if set(codes[~stimulus]) - {201, 202} or set(codes[stimulus]) - {10 * a + b for a in range(1, 6) for b in range(1, 6)}:
    raise ValueError(f"Unexpected event codes: {sorted(set(codes))}")

# Rare: the letter is the block's target (code 11, 22, ... 55); Frequent: any other letter. As in the ERP
# CORE bins, a trial counts only when the next response, 200-1000 ms after the stimulus, is correct
# (201); other stimuli are marked "Rare error" or "Frequent error". Stimuli move 26 ms later, rounded
# down to a sample, like pop_erplabShiftEventCodes with 'Rounding' 'earlier'.
shift = int(np.floor(0.026 * sfreq))
onsets, labels = [], []
for i in np.flatnonzero(stimulus):
    following = [j for j in range(i + 1, len(codes)) if not stimulus[j]]
    window = [j for j in following if 0.2 * sfreq < samples[j] - samples[i] <= 1.0 * sfreq]
    correct = bool(window) and codes[window[0]] == 201
    kind = "Rare" if codes[i] // 10 == codes[i] % 10 else "Frequent"
    onsets.append(samples[i] + shift)
    labels.append(kind if correct else kind + " error")
for i in np.flatnonzero(~stimulus):
    onsets.append(samples[i])
    labels.append("Correct" if codes[i] == 201 else "Error")
order = np.argsort(onsets, kind="stable")
onsets = [int(onsets[i]) for i in order]
labels = [labels[i] for i in order]

# Channels in µV: EEG minus the mean of P9 and P10 (which leave the montage), HEOG left minus right,
# VEOG lower minus FP2, each without its DC offset and high-passed at 0.1 Hz (Butterworth, zero phase).
x = raw.get_data() * 1e6
index = {name: i for i, name in enumerate(raw.ch_names)}
mastoids = (x[index["P9"]] + x[index["P10"]]) / 2
names = [name for name in scalp if name not in ("P9", "P10")] + ["HEOG", "VEOG"]
data = np.array([x[index[name]] - mastoids for name in names[:-2]] +
                [x[index["HEOG_left"]] - x[index["HEOG_right"]], x[index["VEOG_lower"]] - x[index["FP2"]]])
data -= data.mean(axis=1, keepdims=True)
data = sosfiltfilt(butter(2, 0.1, "highpass", fs=sfreq, output="sos"), data, axis=1)

# pybv takes volts and writes the markers at exact samples (MNE annotations round onsets to microseconds).
with TemporaryDirectory(dir=out) as staging:
    header = Path(staging) / f"{stem}.vhdr"
    pybv.write_brainvision(data=data * 1e-6, sfreq=sfreq, ch_names=names, fname_base=stem, folder_out=staging,
                           events=[{"onset": o, "description": d, "type": "Comment"} for o, d in zip(onsets, labels)],
                           unit="µV", fmt="binary_float32")
    check = mne.io.read_raw_brainvision(header, verbose=False)
    assert check.ch_names == names and check.info["sfreq"] == sfreq
    np.testing.assert_allclose(check.get_data() * 1e6, data, atol=1e-3, rtol=1e-6)
    assert [label.split("/")[-1] for label in check.annotations.description] == labels
    assert np.array_equal(np.rint(check.annotations.onset * sfreq).astype(int), onsets)
    for ext in (".eeg", ".vmrk", ".vhdr"):
        header.with_suffix(ext).replace(out / header.with_suffix(ext).name)

print(f"{len(names)} channels, {sfreq:g} Hz, {data.shape[1]} samples/channel ({data.shape[1] / sfreq:.0f} s)")
for label in sorted(set(labels)):
    print(f"{labels.count(label):4d}  {label}")
print(out / f"{stem}.vhdr")
