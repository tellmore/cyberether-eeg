# /// script
# requires-python = ">=3.11"
# dependencies = ["mne>=1.9,<2", "pybv==0.7.6"]
# ///
"""Convert the DREAMS Sleep Spindles Database to BrainVision, with expert spindles and stages as markers.

The database (CC BY-NC-ND 3.0, University of Mons TCTS Lab and ULB CHU de Charleroi Sleep Laboratory)
is not downloaded here: get it from https://zenodo.org/records/2650142, unpack DatabaseSpindles.rar and
pass the DREAMS folder (or DatabaseSpindles itself). The converted files stay in recordings/, which is
not tracked by Git; the licence does not allow publishing them.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mne
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / "recordings" / "dreams-spindles"
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("dreams", type=Path, help="DREAMS folder, or its unpacked DatabaseSpindles folder")
args = parser.parse_args()
source = args.dreams if (args.dreams / "excerpt1.edf").exists() else args.dreams / "DatabaseSpindles"
if not (source / "excerpt1.edf").exists():
    parser.error(f"No excerpt1.edf in {args.dreams} or its DatabaseSpindles folder: unpack DatabaseSpindles.rar.")
out.mkdir(parents=True, exist_ok=True)

# Spindle counts from the database description; expert 2 scored only excerpts 1-6.
expected = {"Spindle E1": [52, 60, 5, 44, 56, 72, 18, 48], "Spindle E2": [115, 52, 44, 25, 86, 87]}
# The documented PSG channels. The other EEG leads (FP2, O2, CZ2) are flat in several excerpts, and the
# ECG's "MV" unit does not fit its values, so they are left out with the respiratory channels.
central = ("C3-A1", "CZ-A1")
others = ["FP1-A1", "O1-A1", "EOG1-A1", "EOG2-A1", "EMG1"]
types = {"C3-A1": "eeg", "CZ-A1": "eeg", "FP1-A1": "eeg", "O1-A1": "eeg",
         "EOG1-A1": "eog", "EOG2-A1": "eog", "EMG1": "emg"}
# R&K stages, one value per 5 s; S3 and S4 are shown as N3 by the viewer.
stage_names = {5: "W", 4: "R", 3: "S1", 2: "S2", 1: "S3", 0: "S4", -1: "MT", -2: "?", -3: "?"}
epoch = 5.0


def events(name):
    path = source / name
    if not path.exists():
        return None
    lines = path.read_text().splitlines()
    if not lines[0].startswith("["):
        raise ValueError(f"{name}: unexpected header {lines[0]!r}")
    values = np.loadtxt(lines[1:], ndmin=2)
    return values.reshape(-1, 2)


def convert(i):
    raw = mne.io.read_raw_edf(source / f"excerpt{i}.edf", preload=True, verbose="error")
    lead = [name for name in central if name in raw.ch_names]
    if len(lead) != 1 or not all(name in raw.ch_names for name in others):
        raise ValueError(f"excerpt{i}: missing documented channels in {raw.ch_names}")
    raw.pick(lead + others)
    rate, seconds = raw.info["sfreq"], raw.n_times / raw.info["sfreq"]
    # The EDF writes its unit as "UV", which MNE does not recognise: it returns microvolt numbers as volts.
    raw.apply_function(lambda x: x * 1e-6, channel_wise=False)
    reference = np.loadtxt(source / f"excerpt{i}.txt", skiprows=1)  # the central channel in µV
    np.testing.assert_allclose(raw.get_data(picks=lead)[0] * 1e6, reference[:raw.n_times], atol=1e-3, rtol=0)
    raw.set_channel_types({name: types[name] for name in raw.ch_names})
    # No dates or patient fields: excerpt 1's header date is unreadable, and the others give the start of
    # the whole night rather than of the excerpt.
    raw.set_meas_date(None)
    raw.info["subject_info"] = None

    hypnogram = np.loadtxt(source / f"Hypnogram_excerpt{i}.txt", skiprows=1).astype(int)
    if len(hypnogram) * epoch != seconds or not set(hypnogram) <= set(stage_names):
        raise ValueError(f"excerpt{i}: hypnogram does not cover {seconds:g} s with known stage codes")
    onset, duration, label = [], [], []
    for k, code in enumerate(hypnogram):  # merge runs of one stage into a single span
        if k and code == hypnogram[k - 1]:
            duration[-1] += epoch
        else:
            onset.append(k * epoch)
            duration.append(epoch)
            label.append(f"Sleep stage {stage_names[code]}")
    counts = {}
    for kind, name in (("Spindle E1", "Visual_scoring1"), ("Spindle E2", "Visual_scoring2"),
                       ("Spindle auto", "Automatic_detection")):
        found = events(f"{name}_excerpt{i}.txt")
        if found is None:
            continue
        if found[:, 0].min() < 0 or (found.sum(axis=1) > seconds).any() or (found[:, 1] <= 0).any():
            raise ValueError(f"excerpt{i}: {kind} spindles fall outside the excerpt")
        counts[kind] = len(found)
        onset += list(found[:, 0])
        duration += list(found[:, 1])
        label += [kind] * len(found)
    for kind, numbers in expected.items():
        if counts.get(kind, 0) != (numbers[i - 1] if i <= len(numbers) else 0):
            raise ValueError(f"excerpt{i}: {counts.get(kind, 0)} {kind} spindles, expected {numbers[i - 1]}")
    order = np.argsort(onset, kind="stable")
    # Nearest samples. MNE's export truncates seconds to samples, so it is given a quarter sample more;
    # for that to stay inside the data, spans reaching the end stop one sample short of it.
    start = np.round(np.array(onset)[order] * rate)
    length = np.clip(np.round(np.array(duration)[order] * rate), 1, raw.n_times - 1 - start)
    annotations = mne.Annotations(start / rate, length / rate, np.array(label)[order])
    raw.set_annotations(mne.Annotations((start + .25) / rate, (length + .25) / rate, annotations.description))

    with TemporaryDirectory(dir=out) as staging:
        header = Path(staging) / f"excerpt{i}.vhdr"
        raw.export(header, fmt="brainvision", verbose="error")
        check = mne.io.read_raw_brainvision(header, verbose="error")
        assert check.ch_names == raw.ch_names and check.info["sfreq"] == rate
        np.testing.assert_allclose(check.get_data(), raw.get_data(), atol=1e-10, rtol=1e-6)
        markers = check.annotations[check.annotations.description != "New Segment/"]
        # Markers that start on the same sample may come back in another order.
        written = sorted(zip(np.round(markers.onset * rate), np.round(markers.duration * rate),
                             (text.split("/")[-1] for text in markers.description)))
        assert written == sorted(zip(start, length, annotations.description))
        for ext in (".eeg", ".vmrk", ".vhdr"):
            header.with_suffix(ext).replace(out / header.with_suffix(ext).name)
    shares = {name: np.mean(hypnogram == code) for code, name in stage_names.items() if np.any(hypnogram == code)}
    print(f"excerpt{i}: {lead[0]}, {rate:g} Hz, {seconds / 60:g} min; "
          + ", ".join(f"{kind} {n}" for kind, n in counts.items()) + "; "
          + " ".join(f"{name} {100 * share:.0f}%" for name, share in shares.items()))


for i in range(1, 9):
    convert(i)
print(out)
