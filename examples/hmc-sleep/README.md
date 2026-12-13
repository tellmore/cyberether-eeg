# Public sleep demo with PhysioNet

Subject SN001 of the Haaglanden Medisch Centrum (HMC) sleep staging database is a 7.1-hour overnight polysomnogram at 256 Hz: four EEG derivations (F4-M1, C4-M1, O2-M1, C3-M2), two EOG (E1-M2, E2-M2), chin EMG and ECG. Trained sleep technicians scored it manually in 30 s epochs by version 2.4 of the AASM guidelines. The 100 MiB EDF holds the signals, and a separate EDF+ holds the scoring. [Original recording](https://physionet.org/files/hmc-sleep-staging/1.1/recordings/SN001.edf) · [Scoring](https://physionet.org/files/hmc-sleep-staging/1.1/recordings/SN001_sleepscoring.edf) · [Dataset and license](https://physionet.org/content/hmc-sleep-staging/1.1/)

## Run the demo

With CyberEther 2.1.0 or 2.0.0, the EEG plugin bundle in this project, and uv installed, run these commands from the project root.

```sh
uv run --script tools/hmc_sleep_demo.py
./"Open EEG Viewer.command" recordings/hmc-sleep-staging-1.1/SN001.vhdr
```

On Windows, run `uv run --script tools\hmc_sleep_demo.py`, then `"Open EEG Viewer.cmd" recordings\hmc-sleep-staging-1.1\SN001.vhdr`.

The script downloads both EDFs from PhysioNet (or uses copies already in `recordings/hmc-sleep-staging-1.1`), checks their SHA-256 against the dataset's published checksums, and converts the recording to the multiplexed float32 BrainVision layout the plugin reads. Each scored epoch becomes a 30 s marker named as in the scoring file (`Sleep stage W`, `N1`, `N2`, `N3` or `R`); Lights off and Lights on become markers on all channels. It checks the channel order, calibrated samples, marker labels, onsets and durations against the EDFs. The scoring covers 854 epochs; the last 30 s of the recording are unscored. The EDFs and converted recording stay under the Git-ignored recordings directory.

New recordings open with the Sleep display filter (0.3–35 Hz for EEG and EOG, 10–100 Hz for EMG).

1. In **BrainVision Source**, set **Window** to 30 and turn on **Page by window**. Each page is now one scored epoch, and the line under the plot reads *Epoch 1 of 855 · Stage W · 23:59:30 – 00:00:00*. Leave **Recording overview** and **Hypnogram** on in **EEG Trace View**; the overview fills in within a few seconds. To hide the clipped ECG row, enter `EEG F4-M1,EEG C4-M1,EEG O2-M1,EEG C3-M2,EOG E1-M2,EOG E2-M2,EMG chin` under **Channels**. This recording's EEG is low in amplitude, so set **Row span** to 100 µV.
2. The **Stages** strip under the overview shows the night as a hypnogram: about five sleep cycles, with N3 in the first half and REM periods (red, drawn thicker) growing longer towards morning. A long awakening interrupts the night after about 2 h 40 min. Hover over the strip to read the time and stage, and click to move there.
3. Click the second N3 block, about 55 minutes in (3240–3300 s). Slow waves dominate the frontal and central EEG rows. They are modest in this recording, about 50–120 µV peak to peak on F4-M1 in the 0.5–2 Hz band, against the 75 µV the AASM N3 rule uses. Press **→** to page on through a brief return to N2 and back into N3; the shading changes colour with the stage.
4. Click the long REM period at about 4 h 19 min (15540 s). Rapid eye movements show on E1 and E2 as opposite-polarity deflections. Compare the chin EMG with a wake page, where it is visibly larger.
5. Enter `Sleep stage R` under **Events**, click the plot, and press **N** or **P** to jump between REM epochs. Clear **Events** to show every stage again.

![CyberEther rendering of SN001 at 3270–3300 s: an N3 epoch with slow waves on the EEG rows, the Stages strip above](SN001-N3.png)

**Data and figure credit.** The screenshot was rendered from Alvarez-Estevez D, Rijsman R (2022), *Haaglanden Medisch Centrum sleep staging database*, version 1.1, PhysioNet. Available under the Creative Commons Attribution 4.0 International License. [Dataset DOI and license](https://doi.org/10.13026/t79q-fr32)

**Scoring and repository references.** Alvarez-Estevez D, Rijsman RM (2021), *Inter-database validation of a deep learning approach for automatic sleep scoring*, PLoS ONE 16(8): e0256111. Pollard et al. (2026), *PhysioNet as a global platform for biomedical research*, Nature Health. [HMC paper](https://doi.org/10.1371/journal.pone.0256111) · [PhysioNet paper](https://doi.org/10.1038/s44360-026-00096-z)
