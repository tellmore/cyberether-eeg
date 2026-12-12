# /// script
# requires-python = ">=3.11"
# dependencies = ["mne>=1.9,<2", "pybv==0.7.6"]
# ///
"""Convert the DREAMS Sleep Spindles and K-complexes Databases to BrainVision, with expert events and
stages as markers.

The databases (CC BY-NC-ND 3.0, University of Mons TCTS Lab and ULB CHU de Charleroi Sleep Laboratory)
are not downloaded here: get them from https://zenodo.org/records/2650142, unpack DatabaseSpindles.rar
and/or DatabaseKcomplexes.rar, and pass the DREAMS folder (every unpacked database in it is converted)
or one database folder. The converted files go to recordings/dreams-spindles and
recordings/dreams-kcomplexes, which are not tracked by Git; the licence does not allow publishing them.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mne
import numpy as np

root = Path(__file__).resolve().parents[1]
# The documented PSG channels of each database; each entry lists the names one lead goes by. The other EEG
# leads (FP2, O2, CZ2) are flat in several excerpts, and the ECG's "MV" unit does not fit its values, so
# they are left out with the respiratory channels.
databases = {
    "DatabaseSpindles": dict(
        out="dreams-spindles", kind="Spindle", excerpts=8, central=("C3-A1", "CZ-A1"),
        others=[("FP1-A1",), ("O1-A1",), ("EOG1-A1",), ("EOG2-A1",), ("EMG1",)],
        # From the database description; expert 2 scored only excerpts 1-6.
        expected={"E1": [52, 60, 5, 44, 56, 72, 18, 48], "E2": [115, 52, 44, 25, 86, 87]}),
    "DatabaseKcomplexes": dict(
        out="dreams-kcomplexes", kind="K-complex", excerpts=10, central=("CZ-A1",),
        # Excerpts 3 and 10 name their EOG leads EOG1-A2 and EOG2-A2.
        others=[("FP1-A2",), ("O1-A2",), ("EOG1", "EOG1-A2"), ("EOG2", "EOG2-A2"), ("EMG1",)],
        # Counted from the scoring files; expert 2 scored only excerpts 1-5.
        expected={"E1": [34, 45, 12, 78, 39, 28, 11, 4, 5, 16], "E2": [19, 8, 3, 14, 20]}),
}
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("dreams", type=Path, help="DREAMS folder, or one unpacked database folder in it")
args = parser.parse_args()
if (args.dreams / "excerpt1.edf").exists():
    first = (args.dreams / "Visual_scoring1_excerpt1.txt").read_text().splitlines()[0]
    found = [name for name in databases if name.removeprefix("Database").lower() in first.lower()]
    if not found:
        parser.error(f"{args.dreams} is neither the spindles nor the K-complexes database ({first!r})")
    sources = {found[0]: args.dreams}
else:
    sources = {name: args.dreams / name for name in databases if (args.dreams / name / "excerpt1.edf").exists()}
    if not sources:
        parser.error(f"No unpacked DatabaseSpindles or DatabaseKcomplexes in {args.dreams}: unpack the .rar files.")
# R&K stages, one value per 5 s; S3 and S4 are shown as N3 by the viewer.
stage_names = {5: "W", 4: "R", 3: "S1", 2: "S2", 1: "S3", 0: "S4", -1: "MT", -2: "?", -3: "?"}
epoch = 5.0


def events(source, name):
    path = source / name
    if not path.exists():
        return None
    lines = path.read_text().splitlines()
    if not lines[0].startswith("["):
        raise ValueError(f"{name}: unexpected header {lines[0]!r}")
    values = np.loadtxt(lines[1:], ndmin=2)
    return values.reshape(-1, 2)


def convert(db, source, out, i):
    raw = mne.io.read_raw_edf(source / f"excerpt{i}.edf", preload=True, verbose="error")
    lead = [name for name in db["central"] if name in raw.ch_names]
    others = [next((name for name in names if name in raw.ch_names), None) for names in db["others"]]
    if len(lead) != 1 or None in others:
        raise ValueError(f"excerpt{i}: missing documented channels in {raw.ch_names}")
    raw.pick(lead + others)
    rate, seconds = raw.info["sfreq"], raw.n_times / raw.info["sfreq"]
    # The EDF writes its unit as "UV", which MNE does not recognise: it returns microvolt numbers as volts.
    raw.apply_function(lambda x: x * 1e-6, channel_wise=False)
    reference = np.loadtxt(source / f"excerpt{i}.txt", skiprows=1)  # the central channel in µV
    np.testing.assert_allclose(raw.get_data(picks=lead)[0] * 1e6, reference[:raw.n_times], atol=1e-3, rtol=0)
    raw.set_channel_types({name: "eog" if name.startswith("EOG") else "emg" if name.startswith("EMG") else "eeg"
                           for name in raw.ch_names})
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
    kind = db["kind"]
    for scorer, name in (("E1", "Visual_scoring1"), ("E2", "Visual_scoring2"), ("auto", "Automatic_detection")):
        found = events(source, f"{name}_excerpt{i}.txt")
        if found is None:
            continue
        scorer = f"{kind} {scorer}"
        if found[:, 0].min() < 0 or (found.sum(axis=1) > seconds).any() or (found[:, 1] <= 0).any():
            raise ValueError(f"excerpt{i}: {scorer} events fall outside the excerpt")
        counts[scorer] = len(found)
        onset += list(found[:, 0])
        duration += list(found[:, 1])
        label += [scorer] * len(found)
    for scorer, numbers in db["expected"].items():
        want, got = numbers[i - 1] if i <= len(numbers) else 0, counts.get(f"{kind} {scorer}", 0)
        if got != want:
            raise ValueError(f"excerpt{i}: {got} {kind} {scorer} events, expected {want}")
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


for name, source in sources.items():
    db = databases[name]
    out = root / "recordings" / db["out"]
    out.mkdir(parents=True, exist_ok=True)
    for i in range(1, db["excerpts"] + 1):
        convert(db, source, out, i)
    print(out)
