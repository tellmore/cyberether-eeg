# Public EEG demo with PhysioNet

Subject 001, run 04 from the EEG Motor Movement/Imagery Dataset contains 125 seconds of 64-channel EEG at 160 Hz. The task alternates rest with imagined left- or right-fist movements. One 2.5 MiB EDF+ contains both samples and events. [Original recording](https://physionet.org/files/eegmmidb/1.0.0/S001/S001R04.edf) · [Dataset and license](https://physionet.org/content/eegmmidb/1.0.0/) · [Run definitions](https://mne.tools/stable/generated/mne.datasets.eegbci.load_data.html)

## Run the demo

On Apple Silicon with CyberEther 2.1.0 or 2.0.0, the EEG plugin bundle in this project, and uv installed, run these commands from the project root.

```sh
uv run --script tools/physionet_demo.py
./"Open EEG Viewer.command" --filter mi recordings/physionet-eegmmidb-1.0.0/S001R04.vhdr
```

The script downloads the EDF from PhysioNet, checks its SHA-256, and converts it locally to the multiplexed float32 BrainVision layout the plugin reads. It standardizes electrode labels and checks channel order, calibrated samples, event labels, onsets and durations against the EDF. The source EDF and converted recording stay under the Git-ignored recordings directory.

`--filter mi` opens the traces with the **Motor imagery 8–30 Hz** display filter, which keeps the mu and beta rhythms over sensorimotor cortex and removes slow drift. Choose another **Display filter** at any time; the waterfall and overview are unaffected.

1. Leave the recording paused at 0 seconds with a 10-second window. In **EEG Trace View → Channels**, enter **C3,Cz,C4**. The filtered rhythms are small at the default 200 µV per row; set **Row span** to 100 for a closer look.
2. Find **T2 at 4.200 seconds** (right-fist imagery cue), followed by **T0 at 8.300 seconds** (rest). Seek to 10 seconds to see **T1 at 12.500 seconds** (left-fist imagery cue).
3. Switch on **Spectral waterfall** and **All-channel grid**. Click **C3** or **C4** to inspect that electrode, then click again to restore the grid. The horizontal axis shows 0–50 Hz. The cue labels describe the task timing; interpreting task-related spectral changes requires comparisons across trials.

![CyberEther rendering of S001R04 from 0 to 10 seconds](S001R04-waterfall.png)

**Data and figure credit.** The screenshot was rendered from Gerwin Schalk (2009), *EEG Motor Movement/Imagery Dataset*, version 1.0.0, PhysioNet. The source dataset is available under the Open Data Commons Attribution License v1.0. [Dataset DOI and license](https://doi.org/10.13026/C28G6P)

**Acquisition and repository references.** Schalk et al. (2004), *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System*. Pollard et al. (2026), *PhysioNet as a global platform for biomedical research*. [BCI2000 paper](https://doi.org/10.1109/TBME.2004.827072) · [PhysioNet paper](https://doi.org/10.1038/s44360-026-00096-z)
