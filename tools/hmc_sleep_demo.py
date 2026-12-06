# /// script
# requires-python = ">=3.11"
# dependencies = ["mne>=1.9,<2", "pybv==0.7.6"]
# ///
"""Prepare HMC Sleep Staging subject SN001 for CyberEther, with its scored sleep stages as markers."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import mne
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / "recordings" / "hmc-sleep-staging-1.1"
out.mkdir(parents=True, exist_ok=True)
base = "https://physionet.org/files/hmc-sleep-staging/1.1/recordings/"
# SHA-256 values from the dataset's SHA256SUMS.txt.
sources = {
    "SN001.edf": "8147d6359b442d411121613eeaf34db51c3f7b5ffd996894049d084bf4b06000",
    "SN001_sleepscoring.edf": "fc2f6d4514ddd0c6f9c03a47122b293896dca38ab4bc8dc60f9edf34cc994561",
}


def fetch(name, digest):
    path = out / name
    if not path.exists():
        partial = path.with_suffix(".part")
        with urlopen(base + name, timeout=60) as response, partial.open("wb") as file:
            while chunk := response.read(1 << 20):
                file.write(chunk)
        partial.replace(path)
    sha = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise ValueError(f"{name} checksum differs from the verified PhysioNet file.")
    return path


edf, scoring = (fetch(name, digest) for name, digest in sources.items())
raw = mne.io.read_raw_edf(edf, preload=True, verbose="error")
# Read the annotations directly: as a raw EDF the scoring file's short data section would crop them.
if mne.io.read_raw_edf(scoring, verbose="error").info["meas_date"] != raw.info["meas_date"]:
    raise ValueError("Scoring and recording EDFs start at different times.")
stages = mne.read_annotations(scoring)

# Stages stay as 30 s spans named as in the EDF ("Sleep stage W", "Sleep stage N1" ... "Sleep stage R").
# Lights off/on name a channel after "@@" that is not in the PSG, so they become all-channel markers.
labels = [label.split("@@")[0] for label in stages.description]
if not all(label.startswith("Sleep stage ") or label in ("Lights off", "Lights on") for label in labels):
    raise ValueError(f"Unexpected scoring labels: {sorted(set(labels))}")
epochs = np.array([label.startswith("Sleep stage ") for label in labels])
if not np.array_equal(stages.onset[epochs], 30.0*np.arange(epochs.sum())) or set(stages.duration[epochs]) != {30.0}:
    raise ValueError("Sleep stages are not consecutive 30 s epochs from the recording start.")
unscored = raw.n_times/raw.info["sfreq"] - 30*epochs.sum()  # SN001 ends with one unscored epoch.
if unscored < 0 or max(stages.onset) > raw.times[-1]:
    raise ValueError(f"Scoring extends beyond the end of the recording ({epochs.sum()} epochs).")
raw.set_annotations(mne.Annotations(stages.onset, stages.duration, labels, orig_time=raw.info["meas_date"]))

with TemporaryDirectory(dir=out) as staging:
    header = Path(staging) / "SN001.vhdr"
    raw.export(header, fmt="brainvision", verbose="error")
    check = mne.io.read_raw_brainvision(header, verbose="error")
    assert check.ch_names == raw.ch_names and check.info["sfreq"] == raw.info["sfreq"]
    np.testing.assert_allclose(check.get_data(), raw.get_data(), atol=1e-10, rtol=1e-6)
    markers = check.annotations[check.annotations.description != "New Segment/"]
    assert [label.split("/")[-1] for label in markers.description] == labels
    for field in ("onset", "duration"):
        np.testing.assert_allclose(getattr(markers, field), getattr(stages, field),
                                   atol=0.5/raw.info["sfreq"], rtol=0)
    for ext in (".eeg", ".vmrk", ".vhdr"):
        header.with_suffix(ext).replace(out / header.with_suffix(ext).name)

print(f"{len(raw.ch_names)} channels, {raw.info['sfreq']:g} Hz, {raw.n_times/raw.info['sfreq']/3600:.2f} h; "
      f"{epochs.sum()} scored epochs, last {unscored:g} s unscored")
counts = {label: labels.count(label) for label in dict.fromkeys(sorted(labels))}
print(", ".join(f"{label}: {n}" for label, n in counts.items()))
print(out / "SN001.vhdr")
