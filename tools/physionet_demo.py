# /// script
# requires-python = ">=3.11"
# dependencies = ["mne>=1.9,<2", "pybv==0.7.6"]
# ///
"""Download and prepare PhysioNet EEGMMIDB subject 001, run 04 for CyberEther."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import mne
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / "recordings" / "physionet-eegmmidb-1.0.0"
out.mkdir(parents=True, exist_ok=True)
edf = out / "S001R04.edf"
url = "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R04.edf"
if edf.exists():
    source = edf.read_bytes()
else:
    with urlopen(url, timeout=60) as response:
        source = response.read()
if hashlib.sha256(source).hexdigest() != "3d161f88e1c00632585287d2ce584c2bc0f08862438eb255ea8723e00fac693d":
    raise ValueError("EDF checksum differs from the verified demo file.")
if not edf.exists():
    edf.write_bytes(source)

raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
mne.datasets.eegbci.standardize(raw)  # Standard case and remove EDF label padding.
with TemporaryDirectory(dir=out) as staging:
    header = Path(staging) / "S001R04.vhdr"
    raw.export(header, fmt="brainvision", verbose=False)
    check = mne.io.read_raw_brainvision(header, verbose=False)
    assert check.ch_names == raw.ch_names and check.info["sfreq"] == raw.info["sfreq"]
    np.testing.assert_allclose(check.get_data(), raw.get_data(), atol=1e-10, rtol=1e-6)
    labels = [label.split("/")[-1] for label in check.annotations.description]
    assert labels == list(raw.annotations.description)
    for field in ("onset", "duration"):
        np.testing.assert_allclose(getattr(check.annotations, field), getattr(raw.annotations, field),
                                   atol=0.5/raw.info["sfreq"], rtol=0)
    for ext in (".eeg", ".vmrk", ".vhdr"):
        header.with_suffix(ext).replace(out / header.with_suffix(ext).name)

print(f"{len(raw.ch_names)} channels, {raw.info['sfreq']:g} Hz, {raw.n_times} samples/channel")
for event in raw.annotations[:4]:
    print(f"{event['onset']:.3f} s  {event['description']}")
print(out / "S001R04.vhdr")
