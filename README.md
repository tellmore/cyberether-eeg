


# CyberEther EEG Viewer

Browse BrainVision EEG recordings in **CyberEther 2.0.0** on **macOS (Apple Silicon)** and **Windows x64**. View filtered or raw traces with sleep and ERP montages, coloured recording events, per-channel multitaper waterfalls, power spectra, a whole-recording spectrogram overview and a hypnogram of scored sleep stages from one shared source tree.

This is an independent, third-party plugin for [CyberEther](https://github.com/luigifcruz/CyberEther). It is not affiliated with or endorsed by the CyberEther project.

**For research and education only.** This viewer is not a medical device and must not be used for clinical diagnosis, monitoring or treatment decisions.

## Choose your platform

| Platform | Launcher | Plugin bundle |
| --- | --- | --- |
| macOS, Apple Silicon | `Open EEG Viewer.command` | `dist/CyberEtherEEG.cep` |
| Windows x64 | `Open EEG Viewer.cmd` | `dist/CyberEtherEEG-windows-x86_64.cep` |

**Build status:** both bundles are version **0.6.0**, which adds the hypnogram strip for recordings with scored sleep stages and the HMC sleep demo. The Mac bundle is tested against the installed macOS CyberEther 2.0.0 runtime. The Windows bundle is built with MSVC (Visual Studio 2026 Build Tools) and tested on Windows 11 x64 with an NVIDIA GPU: the DSP unit tests and all synthetic GPU integration checks pass, and the PhysioNet demo recording opens and closes cleanly in CyberEther 2.0.0. Intel Macs and Windows ARM64 are not covered by these bundles.

## Quick start

1. Install CyberEther **2.0.0** for your platform.
2. Download/extract this project, including `dist/` and `examples/`.
3. Install Python 3 to use the launcher. On Windows, include Tkinter (the standard Python installer normally supplies it).
4. Double-click the launcher for your platform and choose a **`.vhdr`** file. On Windows you can also drag the header onto the `.cmd` launcher.
5. Keep the header's referenced **`.eeg`** and **`.vmrk`** files available alongside it. Download cloud-hosted files locally before opening them.

The launchers load the plugin for that session and save an editable flowgraph per recording in `recordings/`. They expect CyberEther at `/Applications/CyberEther.app` on Mac or `%LOCALAPPDATA%\CyberEther\current` on Windows. For other installation locations, register the plugin directly in CyberEther as described below.

## Try a public EEG recording

Two demos download public PhysioNet recordings, prepare them for CyberEther, and walk through the viewer:

- The [motor-imagery demo](examples/physionet/README.md) uses one 64-channel run and shows event markers and the waterfall display.
- The [sleep demo](examples/hmc-sleep/README.md) uses one scored overnight polysomnogram and shows the hypnogram, stage shading and 30 s paging.

For sleep spindles and K-complexes, `tools/dreams_demo.py` converts the [DREAMS](https://zenodo.org/records/2650142) Sleep Spindles and K-complexes Databases (University of Mons TCTS Lab and ULB CHU de Charleroi Sleep Laboratory, CC BY-NC-ND 3.0). The databases are not downloaded by the script: get them from Zenodo, unpack `DatabaseSpindles.rar` and/or `DatabaseKcomplexes.rar`, and run `uv run --script tools/dreams_demo.py PATH/TO/DREAMS` to convert every unpacked database (or pass one database folder). It writes the eight 30-minute spindle excerpts to `recordings/dreams-spindles/` and the ten 30-minute K-complex excerpts to `recordings/dreams-kcomplexes/`, with the central EEG, FP1, O1, both EOG channels and chin EMG. The R&K stages (5 s epochs) become stage markers, and each event scored by expert 1 (all excerpts), expert 2 (spindle excerpts 1–6, K-complex excerpts 1–5) or the authors' automatic detector becomes a span marker named `Spindle E1`, `Spindle E2` or `Spindle auto` (`K-complex E1` and so on), so the Events filter can step through one scorer's events. The licence does not allow redistributing the converted files. `uv run --script tools/score_dreams.py` then scores detections against expert 1, expert 2, their union and their intersection, event by event, beside the experts' agreement with each other: span markers in the excerpts (`--markers NAME`), CSV files (`--csv DIR`), or YASA's detector (`--yasa`). `--database kcomplexes` scores against the K-complexes instead, with `--yasa` running YASA's slow-wave detector; K-complexes are not slow waves, so there recall in N2 is the meaningful number. Events match by intersection over union of at least 0.2 (`--iou`), or with `--match peak` when the detection's peak (a CSV's `NegPeak` or `Peak` column, or else its middle) falls inside the expert's span, widened by `--tolerance` seconds. `--stages N2,N3` restricts scoring to those stages, and `--per-excerpt` adds F1 for each excerpt. To score the viewer's own spindle detector, write its candidates for each excerpt with `build/2.0.0/spindle_detect recordings/dreams-spindles/excerptN.vhdr DIR/excerptN.csv` and pass `--csv DIR`.

## Viewer videos

The first two clips show subject 001, run 04 from PhysioNet’s EEG Motor Movement/Imagery Dataset, played in real time; the third tours a scored night. They are rendered frame by frame from the plot surface CyberEther displays.

**Traces:** C3, Cz and C4 play from 0 to 15 seconds with the Motor imagery display filter (8–30 Hz) at 100 µV per row, so the sensorimotor mu and beta rhythms fill each row without slow drift. Task periods are shaded by condition (T0 rest, T1 left-fist and T2 right-fist imagery) as they scroll past. The box in the whole-run spectrogram overview above follows the current window.

https://github.com/user-attachments/assets/cca699db-8729-4517-9f72-999fa56dcb61

**Spectral waterfall:** multitaper spectra for all 64 channels play with band guides above each column and task onsets as coloured lines. After 6 seconds the CP4 tile is clicked (outlined in white) and expands to a full-size waterfall with frequency and time axes, which keeps playing. Clicking it again returns to the grid.

https://github.com/user-attachments/assets/5e077b25-8aa6-4004-8239-32b6a419dddb

**Hypnogram:** subject SN001 of the HMC Sleep Staging database, a 7-hour night, in 30 s pages with the Sleep display filter at 100 µV per row. The Stages strip under the overview steps through the scored stages; the pointer sweeps along it while the readout gives the time, clock time and stage. Clicking an early deep-sleep block moves the window to an N3 epoch dominated by slow waves, and the arrow key pages on through N2 and back into N3. Clicks then go to a REM period, with rapid eye movements on E1/E2, and to a long awakening in the middle of the night. Each epoch is shaded in its stage colour, and the line under the plot names the stage.



https://github.com/user-attachments/assets/438f2941-7475-4035-a10b-27c0f5183e6e



The motor-imagery recording is from Schalk (2009), EEG Motor Movement/Imagery Dataset, version 1.0.0, PhysioNet. [Dataset DOI and license](https://doi.org/10.13026/C28G6P) · The sleep recording is from Alvarez-Estevez and Rijsman (2022), Haaglanden Medisch Centrum sleep staging database, version 1.1, PhysioNet, under CC BY 4.0. [Dataset DOI and license](https://doi.org/10.13026/t79q-fr32)

## Browse a recording

- **BrainVision Source** opens paused. Set **Seek to** in elapsed seconds, set **Window** to the number of seconds across the plot, and use **Play** to advance or pause. The left and right times and total duration appear above the traces.
- **Recording overview** (Traces display, on for new recordings) adds a strip above the traces with a 0–25 Hz spectrogram of the whole recording: multitaper windows of the largest power of two up to 4 s (about 2 s at 250, 500 or 1,000 Hz) with 50% overlap, power-averaged over up to six EEG rows of the current montage (including derivations). It is computed in the background with its own reader and fills in from left to right with a progress note; a 30-minute, 64-channel, 1 kHz recording takes a few seconds once the file is local. The white box marks the current window, coloured ticks mark events, and clicking the strip centres the window on that time (snapped to its epoch when paging). **Power scale** applies here too: absolute dB uses the 2nd–98th percentile range of the recording, and relative shows each frequency against its median over the recording. Changing the montage restarts the computation; long recordings (an 8 h night) take proportionally longer.
- **Hypnogram** (Traces display, on by default) appears under the overview, or in its place, when the recording has sleep-stage markers. Stages are read from marker descriptions such as `Sleep stage N2` (EDF+), `Sleep stage 4` and `Sleep stage ?` (Sleep-EDF), `Stage 2`, or bare `W`, `N1`–`N3`, `R` or `REM`; R&K stage 4 counts as N3, and a stage marker without a duration lasts until the next one. The strip, labelled **Stages**, steps through W, R, N1, N2 and N3 from top to bottom over the whole recording, with REM drawn thicker and unscored or movement epochs shaded grey. The white box marks the current window (on both strips, a window too narrow for a box, such as 30 s of a night, is a faint line with white caps), hovering shows the stage and clock time, and clicking centres the window there. Stage markers keep the same fixed colours in the traces, so each 30 s epoch is shaded by its stage, and the line under the plot shows the stage at the middle of the window (for example *Epoch 21 of 855 · Stage N2 · 00:10:00 – 00:10:30*). The [sleep demo](examples/hmc-sleep/README.md) prepares a public scored night to try it on.
- **Spindle candidates** (Traces display, off by default) marks possible sleep spindles on each EEG row (up to eight) with an orange shaded span and a bar along the row's lower edge; hovering one shows its time, duration, frequency and peak-to-peak amplitude, and the line under the plot counts the candidates in the window and the recording. Click the plot, then press **Shift+N** or **Shift+P** to centre the next or previous spindle in the window; candidates that overlap on several rows count as one step, the one stepped to is shaded more strongly and outlined, and the line under the plot adds its place, for example "3 of 291 events". Plain **N** and **P** still step through events. A **Spindles** strip under the hypnogram (or under the overview) shows spindles per minute across the recording, in bins of 10 s to 20 min chosen to give at most 250 (2 min for a night of up to 8 hours); spindles seen on several rows count once, and with stage markers each bar is the rate over the bin's N1–N3 time and bins with none are greyed. The scale is fixed per recording and shown at the left, a white tick marks the spindle last stepped to, and hovering or clicking works as on the hypnogram. The detector follows YASA's `spindles_detect` (Vallat & Walker 2021, based on the A7 algorithm of Lacourse et al. 2019): a stretch counts when, smoothed over 100 ms, 12–15 Hz power is at least 20% of 1–30 Hz power, the 12–15 Hz and 1–30 Hz signals correlate at r ≥ 0.65, and the 12–15 Hz RMS exceeds its mean plus 1.5 trimmed SD (capped at 10 µV); candidates last 0.5–2 s, and gaps under 0.5 s are merged. The whole recording is read once in the background and kept at about 100 Hz, so a 7-hour night takes about 2 s per row; with stage markers only N1–N3 is searched and the thresholds come from those stages. These are candidates for review, not scored spindles: on the eight DREAMS excerpts the detector agrees with YASA 0.8.1 at F1 0.93, and with the experts about as well as YASA does (F1 0.36 against expert 1, where the two experts agree with each other at F1 0.46).
- For sleep scoring, set **Window** to 30 and turn on **Page by window**: seeks snap to the start of the containing 30 s epoch and **Play** advances one whole page per 30 s. Click the plot and use **←/→** or **Page Up/Page Down** to step one window (with or without paging), and **Home/End** for the first and last page. The traces show faint 1 s gridlines with labelled seconds, and the line under the plot gives the epoch number (when the window starts on an epoch boundary) and the wall-clock time from the recording's New Segment marker, for example *Epoch 21 of 61 · 13:00:37 – 13:01:07*. The hover readout includes the clock time too.
- **EEG Trace View** starts with the first eight channels. Enter a comma-separated list such as `Fp1,Fz,Cz,O1,LOc,ROc,Aux1` under **Channels** to change their order and selection. Up to 24 rows fit in one view. Each row can also be a derivation: `C3-TP10` (bipolar), `Cz-avg` (minus the common average of all EEG channels), or `C3-(TP9+TP10)/2` (linked reference). Add `:eog`, `:emg`, `:ecg`, `:eeg` or `:misc` to set a row's kind, for example `Aux1:emg`; otherwise kinds are inferred from names. **Montage** presets fill **Channels** with derivations resolved for the open recording: **AASM sleep** uses F4/C4/O2 against M1 (or A1, TP9, T9), falling back to the F3/C3/O1–M2 backup derivations when only the right mastoid exists, plus E1/E2 (LOc/ROc) against M2 and a chin EMG pair when present. **10-20 subset** keeps the 19 standard sites the recording has, and **Frontal ERP** shows frontal and midline sites against the average reference. Editing **Channels** afterwards switches **Montage** back to **Custom**. Expand the trace surface and hover for the original calibrated sample and time.
- Set **Display** to **Spectral waterfall** in **EEG Trace View** to see all recording channels in a labeled grid (8 × 8 for a 64-channel recording). Click a tile to expand that channel and click the expanded plot to return. Turn **All-channel grid** off for a single waterfall of the first channel in **Channels**. Overlapping windows reuse spectra aligned to recording time. Each row is the spectrum of a segment centred on its time; half a segment of recording just outside the window is read so the first and last moments get their own rows (only the very start and end of a recording repeat the nearest row). Frequency runs left to right (0 Hz to **Max frequency**, default 50 Hz, capped at Nyquist; 25 Hz covers most sleep activity), and newer times appear at the top. **Spectral estimate** defaults to **Multitaper**: each row averages three DPSS (Slepian) tapers with time-half-bandwidth NW = 2, which removes most of the speckle of a single periodogram at a cost of about ±2 Hz smoothing for 1 s rows. **Welch** averages three half-length Hann segments; **Single Hann** is the original, noisiest estimate. **Power scale → Absolute dB** colours one-sided power density on a fixed −20 to +40 dB scale referenced to 1 µV²/Hz. **Relative to median** subtracts each channel's median level per frequency over the window and shows ±10 dB on a diverging blue–dark–amber scale, which removes the 1/f slope so bursts of alpha, sigma or delta stand out. At 1,000 Hz each row is 1,024 mean-subtracted samples with a normal hop of 128 samples; the estimator and row length are noted under the plot. Short windows use a smaller FFT. Switch **Display** back to **Traces** to return at the current position. Graphs saved with the older *Spectral waterfall* toggle open in the waterfall display.
- **Row span** sets the full voltage range of each EEG row; **EOG row span** and **EMG row span** set it for those kinds, which are drawn in violet and yellow. A scale bar per kind in the bottom-right corner shows a round voltage (for example 50 µV), and red ticks on a row's edge mark where its trace leaves the row and is clipped. **Negative up** flips the polarity, as in clinical EEG and much of the ERP literature. **Center traces** subtracts each channel's visible median for display. The output tensor and cursor readout always use calibrated µV. Peaks outside a row are clipped visually.
- **Display filter** applies zero-phase (forward-backward Butterworth) filtering to the traces only. **Sleep (AASM)** uses 0.3–35 Hz for EEG and EOG, 10–100 Hz for EMG and 0.3–70 Hz for ECG; **ERP** uses 0.1–30 Hz; **Motor imagery** uses 8–30 Hz, keeping the sensorimotor mu (8–12 Hz) and beta (13–30 Hz) rhythms; **Custom** exposes high-pass and low-pass fields; **Raw** turns filtering off. **Line-noise notch** adds a 50 or 60 Hz notch. Cutoffs above 90% of Nyquist are skipped and the header shows what is actually applied. The viewer reads up to 10 s of real recording on each side of the window so filters settle before the visible edge; only the true start and end of a recording are extended by reflection. Signal kinds are inferred from names (LOc/ROc/E1/E2/EOG → EOG, EMG/Chin → EMG, ECG/EKG → ECG, Aux → misc, unfiltered). The cursor readout shows the raw value with the filtered value in parentheses; the output tensor is never filtered. New recordings opened with the launcher start with the Sleep preset; pass `--filter raw`, `sleep`, `erp`, `mi` or `custom` to the launcher to open with another, which is then saved with that recording's flowgraph.
- **Events** are coloured by kind: each marker type and description (for example T0, T1 and T2, or S 1 and R 1) gets its own colour in order of first appearance, and New Segment markers are grey. Markers with a duration are drawn as a shaded span with a coloured bar along the top. Labels sit in two lanes above the traces so neighbouring events do not overlap; a span that began before the window is labelled ◂ at the left edge. Enter comma-separated types or descriptions under **Events** (for example `T1,T2` or `Stimulus`) to show only those. Click the plot, then press **N** or **P** to jump to the next or previous shown event; the window moves so the event sits 20% from the left, leaving a baseline, and **Seek to** updates to match. Events also appear on the waterfall as coloured lines at their onset times, with duration bars along the left edge.
- **View size** follows the EEG Trace View node or detached window: drag the node larger (or detach the plot) and the traces, waterfall and spectrum fill it at the display's native resolution, with text kept at its normal size. Views narrower than about 1180 × 520 points are drawn at a reduced scale so the header and axes still fit.
- **Band guides** mark δ 0.5–4, θ 4–8, α 8–12, σ 11–16 (spindles) and β 16–30 Hz with faint boundary lines at 4, 8, 12, 16 and 30 Hz and Greek labels above the waterfall and above every column of the grid. σ overlaps the top of α by convention.
- **Display → Power spectrum (PSD)** plots averaged power spectra of the displayed rows over the window: Welch estimates from 50%-overlapping Hann segments of about 2 s (rounded up to a power of two), one-sided, in dB re 1 µV²/Hz on an automatic 10 dB grid. Spectra use the raw rows, not the display filter. Bands are shaded alternately, a legend names each row, and hovering reports the frequency and the level of the nearest curve.
- To start at a particular recording from Terminal, pass its path to the launcher, for example `./"Open EEG Viewer.command" "/path/to/recording.vhdr"`. Add `--filter mi` (or `erp`, `raw`) to choose the display filter, as in `./"Open EEG Viewer.command" --filter erp "/path/to/recording.vhdr"`; on Windows use `"Open EEG Viewer.cmd" --filter erp C:\path\to\recording.vhdr`.

For persistent registration in CyberEther 2.0.0, open **Settings → Registry → Plugins → Add** and select the bundle for your platform from the table above. CyberEther copies it into plugin storage. Open `examples/eeg-viewer.yml` or the bundled example and select a header in **BrainVision Source**. When updating a registered plugin, replace/re-register the bundle and restart CyberEther; changing the project copy alone does not update the registered copy.

## Supported data

The reader handles BrainVision recordings with text headers and markers (UTF-8, or ANSI/Latin-1 converted to UTF-8 when the file declares `Codepage=ANSI`), multiplexed little-endian IEEE float32 recordings, and channel resolutions in µV, mV, V or nV (a blank resolution means 1 and a blank or missing unit means µV). PyCorder marker channel `-1` is accepted as an all-channel marker (the same scope as channel `0`). Negative positions and sizes remain invalid. Output is an F32 tensor shaped `[channel, sample]` with sample and channel axes. Tensor attributes carry sample rate, names, references, marker timing and channel scope, the current zero-based frame, and valid sample count. A partial final window is padded with NaNs and the viewer leaves the unused time blank. Playback stops advancing at the last full window. Seeking can start at any frame, including the final one.

## Build from source

### macOS (Apple Silicon)

The released bundle targets the installed CyberEther 2.0.0 app. Building from source requires Xcode Command Line Tools, pkg-config, Meson 1.11 or newer, Ninja, glslang, spirv-cross, Python 3 and NumPy. Use matching tagged source to generate development headers and link the plugin to the app's own Jetstream library. Run from this project folder with a separate directory for upstream source and SDK build files.

```sh
git clone --depth 1 --branch v2.0.0 https://github.com/luigifcruz/CyberEther.git ../CyberEther-2.0.0
meson setup ../CyberEther-2.0.0-sdk ../CyberEther-2.0.0 --default-library=shared --buildtype=release -Dtests=false -Dexamples=false -Dremote=disabled -Dinference=disabled
python3 tools/build.py ../CyberEther-2.0.0 ../CyberEther-2.0.0-sdk
```

Meson downloads the upstream build dependencies during SDK configuration. The packaging script uses the official 2.0.0 bundler. Loading the packaged plugin needs only the app and macOS system frameworks; the `.command` launcher also requires Python 3.

### Windows x64

Requires CMake, MSVC C++ Build Tools with Windows SDK, Python 3, the CyberEther
v2.0.0 source tree, and fmt 11.2.0 source. Run:

```powershell
python tools/build_windows.py C:\path\CyberEther-2.0.0 C:\path\fmt-11.2.0
```

Use `--app C:\path\CyberEther\current` for a nondefault installation.
The script generates an import library from the installed DLL, uses the matching
public headers and static release CRT, and packages a separate Windows bundle.
The original Mac bundle is not overwritten. The reduced public-header config is
for this plugin only; it is not a general CyberEther backend development SDK.


## Validation

Run `python3 tools/run_tests.py` after building (on Windows, `python tools\run_tests.py` after `tools/build_windows.py`). It runs the DSP unit tests (on Mac also with the portable FFT that Windows uses) and the GPU integration test with a freshly generated synthetic recording. On Mac, `--reference FIRST.vhdr SECOND.vhdr` adds the regression against two private reference recordings. `--snapshots RECORDING.vhdr` renders trace, waterfall and PSD images into `build/snapshots`. `tests/dsp_reference.py` compares the filters and Welch estimate against SciPy (`uv run tests/dsp_reference.py DIR` after `dsp_test dump DIR`). On a Mac with mingw-w64, `python3 tools/windows_syntax_check.py CYBERETHER_SOURCE` compiles every source's Windows branches before a Windows build.


Windows integration tests exercise the installed runtime and Vulkan texture capture with a synthetic recording: calibrated samples, trace colors, marker timing, a known 10 Hz spectral peak, grid expansion/restoration, seeking, play/pause, channel selection, and final-window NaN padding, the hypnogram strip (stage levels, click-to-seek and its on/off option) on a copy of the recording scored as W, N3 and R, and spindle candidates on a 250 Hz recording with four planted spindles (including stepping through them with Shift+N and Shift+P, and the density strip's bars and click-to-seek). `dsp_test` also checks the spindle detector on planted spindles, its stage mask, and the background pass on a 500 Hz file with a 120 Hz component and a spindle across a read boundary. The reader was also checked against a PyCorder recording with a `-1` marker channel. Personal recordings are not included.

**Known runtime issue on Windows:** with an NVIDIA GPU, CyberEther 2.0.0 can crash with `0xC0000005` at process exit, while `jetstream.dll` destroys its Vulkan backend during DLL shutdown (`LdrShutdownProcess` → `Backend::Vulkan::~Vulkan` → NVIDIA driver → null call); the plugin DLL is already unloaded by then. `integration_verify.exe` therefore ends with `TerminateProcess` after its PASS line on Windows, so `tools/run_tests.py` reports the real result. The CyberEther app itself exited cleanly in testing.

`tests/make_synthetic.py` creates the synthetic fixture; `tests/integration_smoke.cc` contains the GPU integration check. The existing `tests/recording_smoke.cc` is a Mac test tied to specific reference recordings. Mac validation also passed the synthetic GPU integration check and the reference-recording regression checks.

The viewer retains CoreGraphics/CoreText drawing and Accelerate FFT on Mac. Windows uses GDI+ drawing and a radix-2 FFT with the same normalization. Platform-specific binaries are packaged separately.

## License

MIT; see [LICENSE](LICENSE). The plugin builds against [CyberEther](https://github.com/luigifcruz/CyberEther) (MIT) and its bundled [{fmt}](https://github.com/fmtlib/fmt) (MIT). The demo recording and screenshots come from PhysioNet under the Open Data Commons Attribution License v1.0 (credited above).
