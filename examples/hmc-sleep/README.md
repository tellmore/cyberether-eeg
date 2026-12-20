# Public sleep demo with PhysioNet

Subject SN001 of the Haaglanden Medisch Centrum (HMC) sleep staging database is a 7.1-hour overnight polysomnogram at 256 Hz: four EEG derivations (F4-M1, C4-M1, O2-M1, C3-M2), two EOG (E1-M2, E2-M2), chin EMG and ECG. Trained sleep technicians scored it manually in 30 s epochs by version 2.4 of the AASM guidelines. The 100 MiB EDF holds the signals, and a separate EDF+ holds the scoring. [Original recording](https://physionet.org/files/hmc-sleep-staging/1.1/recordings/SN001.edf) · [Scoring](https://physionet.org/files/hmc-sleep-staging/1.1/recordings/SN001_sleepscoring.edf) · [Dataset and license](https://physionet.org/content/hmc-sleep-staging/1.1/)

## Run the demo

With CyberEther 2.1.0, the EEG plugin bundle in this project, and uv installed, run these commands from the project root.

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

## Spindles, slow oscillations and the night summary

Keep the 30 s pages and the seven rows from step 1.

1. In **EEG Trace View**, turn on **Spindle candidates** and **Slow oscillations**. The whole night is searched in the background (spindles in N1–N3, slow waves in N2–N3), and a **Spindles** and a **Slow osc.** strip appear under the Stages strip with the rate per minute across the night. Set **Row span** to 150 µV so that the slow waves are not clipped.
2. Set **Seek to** 8130 (*Epoch 272 of 855 · Stage N2 · 02:15:00 – 02:15:30*). Three spindles span the EEG rows at about 8144, 8151 and 8155 s, shaded orange. Two slow oscillations on F4-M1 and one on C4-M1 at 8132–8135 s are shaded magenta, with a white tick at each wave's sigma peak. Hover over one to read its measurements; the line under the plot counts the events on this page and in the night.
3. Click the plot and press **Shift+N** to step to the next spindle (**Alt+N**, or Option+N on a Mac, for slow oscillations). **A** accepts it (✓) and **X** rejects it (✗), each moving on to the next one, and **U** clears the decision. Decisions are saved at once to `SN001-review.csv` beside the recording; delete that file to start over. To add a spindle the detector missed, drag across it on its row and press **S**.
4. Set **Display** to **Sleep event summary**. With **Sleep stages** at N2 + N3 (226.5 minutes of this night) and no decisions yet, the **Tables** page counts 1,144 spindles on the four EEG rows (1.26 per minute averaged over rows, 13.3 Hz on average) and 225 slow oscillations (0.25 per minute), whose sigma peaks fall at a mean phase of +9°, close to the up-state, with R 0.24.
5. Set **Page** to **Waveforms** for the averaged spindle and slow oscillation of each row, with 95% confidence bands, and the phase of every slow wave's sigma peak in a circular histogram. **E** saves the page as CSV beside the recording.

![SN001 at 8130–8160 s with spindle candidates and slow oscillations on, one spindle accepted and one rejected](SN001-sleep-events.png)

*The page at 8130 s from step 2, after accepting the spindle at 8151 s and rejecting the one at 8155 s. These decisions are for illustration, not expert scoring.*

![Tables page of the sleep event summary for SN001 over N2 and N3](SN001-summary-tables.png)

![Waveforms page of the sleep event summary for SN001: averaged spindles and slow oscillations per row, and the slow-wave phase histogram](SN001-summary-waveforms.png)

The detected events are candidates for review, not expert-scored spindles or slow waves; this dataset scores sleep stages only.

**Data and figure credit.** The screenshots were rendered from Alvarez-Estevez D, Rijsman R (2022), *Haaglanden Medisch Centrum sleep staging database*, version 1.1, PhysioNet. Available under the Creative Commons Attribution 4.0 International License. [Dataset DOI and license](https://doi.org/10.13026/t79q-fr32)

**Scoring and repository references.** Alvarez-Estevez D, Rijsman RM (2021), *Inter-database validation of a deep learning approach for automatic sleep scoring*, PLoS ONE 16(8): e0256111. Pollard et al. (2026), *PhysioNet as a global platform for biomedical research*, Nature Health. [HMC paper](https://doi.org/10.1371/journal.pone.0256111) · [PhysioNet paper](https://doi.org/10.1038/s44360-026-00096-z)
