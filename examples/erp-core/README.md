# Public ERP demo with ERP CORE

ERP CORE (Kappenman et al., 2021) is a set of six short tasks, each designed to produce a well-known event-related potential, recorded from 40 adults. This demo uses participant 001 of the **P3 active visual oddball** task.

- **The task:** the letters A to E appear in random order. In each block one letter is the target. The participant presses one button for the target and another for every other letter.
- **Rare and Frequent:** the target appears on 20% of trials (Rare) and the other letters on 80% (Frequent). Rare letters produce a larger P3, a positive wave peaking around 300–600 ms over central and parietal sites.
- **The recording:**
  - 7.8 minutes of BioSemi EEG at 1024 Hz;
  - 28 scalp channels after the reference, plus HEOG and VEOG;
  - 200 letters (35 Rare and 160 Frequent answered correctly), and the button presses.

[Dataset and license](https://osf.io/thsqg/) · [P3 files](https://osf.io/etdkz/) · [ERP CORE processing scripts](https://github.com/lucklab/ERP_CORE)

## Run the demo

With CyberEther 2.1.0, the EEG plugin bundle in this project, and uv installed, run these commands from the project root.

```sh
uv run --script tools/erp_core_demo.py
./"Open EEG Viewer.command" --filter erp recordings/erp-core-p3/sub-001_task-P3.vhdr
```

On Windows, run `uv run --script tools\erp_core_demo.py`, then `"Open EEG Viewer.cmd" --filter erp recordings\erp-core-p3\sub-001_task-P3.vhdr`.

The script downloads the EEGLAB files of the BIDS-compatible release from OSF (or uses copies already in `recordings/erp-core-p3`), about 67 MB. It checks their SHA-256 against the values OSF lists. It then follows the first step of the ERP CORE P3 pipeline, except for the downsampling:

- **Event timing:** letter codes move 26 ms later, to allow for the monitor's delay.
- **Reference:** EEG is referenced to the average of the mastoid-area channels P9 and P10, which then leave the montage.
- **Eye channels:** HEOG is left minus right, and VEOG is below the eye minus FP2.
- **Drift:** a 0.1 Hz high-pass (zero-phase Butterworth) removes the BioSemi DC offsets and slow drift.

**Markers:**
- A letter is marked **Rare** when it was the block's target and **Frequent** when it was not. As in the ERP CORE bins, this applies only when the next button press, 200–1000 ms after the letter, was correct. Otherwise the letter is marked **Rare error** or **Frequent error**.
- Button presses are marked **Correct** or **Error**.

The script writes multiplexed float32 BrainVision at 1024 Hz with each marker at its exact sample, and checks the result by reading it back with MNE. The downloaded and converted files stay under the Git-ignored recordings directory.

`--filter erp` opens the traces with the **ERP 0.1–30 Hz** display filter.

1. In **EEG Trace View → Channels**, enter `Fz, FCz, Cz, CPz, Pz, P3, P4, Oz` (keep **Montage** on Custom; the data are already referenced). Add `VEOG, HEOG` to watch blinks and eye movements: the letters are frequent enough that one appears every 1.2–1.4 s.
2. Set **Display** to **Epoch average** and **Epoch events** to `Rare,Frequent`, keeping the default window of −0.2 to 0.8 s, the baseline of −0.2 to 0 s and **Reject above** 150 µV. With these eight rows, 158 of 160 Frequent and all 35 Rare epochs are kept. Rejection only looks at the EEG rows shown, so a different set of channels can keep or reject other epochs.

   Rare and Frequent share an early visual response. From about 300 ms, Rare rises above Frequent at Fz to Pz. At Pz, from 300 to 600 ms, Rare averages 11.8 µV and Frequent 5.0 µV. **Page → Butterfly + GFP** overlays the rows for each condition. Press **E** to save the averages as `sub-001_task-P3-epochs.csv`.

   ![Epoch average of Rare and Frequent letters on eight central and parietal rows](P3-epoch-average.png)

3. Set **Display** to **Time-frequency (ERSP / ITC)**. Set **Epoch start** to −0.5 and **Epoch end** to 1 s, **Baseline start** to −0.5 and **Baseline end** to −0.1 s, and **Highest frequency** to 30 Hz; enter `Fz, Cz, Pz` under **Channels** to give each tile more room. The next letter arrives 1.2–1.4 s after each one, so longer windows would overlap the next trial.
   - **Page → ERSP (power change):** after the letter, alpha (8–12 Hz) and beta power drop below the baseline (blue) for both conditions. Delta and theta power (2–6 Hz) rise (red), more for Rare at Pz.
   - **Page → ITC (phase locking):** the low frequencies phase-lock to the letter just after it appears. With 160 Frequent epochs, chance ITC is about 0.08, so the patch at 2–5 Hz stands out clearly. Rare, with 35 epochs, has a chance level of about 0.17 and looks noisier.

   ![ERSP of Rare and Frequent letters at Fz, Cz and Pz](P3-ersp.png)

   ![Inter-trial coherence of Rare and Frequent letters at Fz, Cz and Pz](P3-itc.png)

**Check against MNE.** On this recording with the eight rows of step 2, MNE 1.13 gives the same plugin results:
- **Epoch average:** Butterworth 0.1–30 Hz, same window, baseline and 150 µV rejection. MNE keeps the same epochs, and every averaged sample agrees within 0.012 µV.
- **Time-frequency:** `tfr_array_morlet` with the same frequencies and cycles. Power agrees within 0.05%, dB within 0.003 and ITC within 0.002; the largest differences are at 2–4 Hz.

**Data and figure credit.** The recording and the screenshots on this page come from ERP CORE: Emily S. Kappenman, Jaclyn L. Farrens, Wendy Zhang, Andrew X. Stewart and Steven J. Luck (2021), *ERP CORE: An open resource for human event-related potential research*, NeuroImage 225, 117465. [Paper](https://doi.org/10.1016/j.neuroimage.2020.117465) · [Resource DOI](https://doi.org/10.18115/D5JW4R)

The data are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), as the dataset's own LICENSE file states. The screenshots on this page are adaptations of the data and are shared under the same licence. The rest of this project is MIT-licensed.
