# CyberEther EEG viewer

Double-click **Open EEG Viewer.command** in Finder and choose a BrainVision **.vhdr** file. Keep the referenced .eeg and .vmrk files alongside the header. Google Drive may download the binary on first access. The launcher opens the recording in CyberEther 2.0.0 on Apple Silicon, loads the plugin for that session, and keeps a separate editable flowgraph per recording in `recordings/`.

## Try a public EEG recording

The [PhysioNet demo](examples/physionet/README.md) downloads one public 64-channel motor-imagery run, prepares it for CyberEther, and walks through its event markers and waterfall display.

## Viewer screenshots

These views show subject 001, run 04 from PhysioNet’s EEG Motor Movement/Imagery Dataset. The screenshots capture the plot surfaces rendered by CyberEther.

**Raw traces** show C3, Cz and C4 with task markers in the first ten seconds.

![Raw EEG traces for C3, Cz and C4 with task markers](examples/physionet/S001R04-traces.png)

**Spectral waterfall** shows all 64 channels across the same time window. Click a tile to enlarge it.

![Grid of 64 channel spectral waterfalls](examples/physionet/S001R04-waterfall.png)

The recording is from Schalk (2009), EEG Motor Movement/Imagery Dataset, version 1.0.0, PhysioNet. [Dataset DOI and license](https://doi.org/10.13026/C28G6P)

## Browse a recording

- **BrainVision Source** opens paused. Set **Seek to** in elapsed seconds, set **Window** to the number of seconds across the plot, and use **Play** to advance or pause. The left and right times and total duration appear above the traces.
- **EEG Trace View** starts with the first eight channels. Enter a comma-separated list such as `Fp1,Fz,Cz,O1,LOc,ROc,Aux1` under **Channels** to change their order and selection. Up to 24 channels fit in one view. Expand the trace surface and hover for the original calibrated sample and time.
- Enable **Spectral waterfall** in **EEG Trace View** to see all recording channels in a labeled grid (8 × 8 for a 64-channel recording). Click a tile to expand that channel and click the expanded plot to return. Turn **All-channel grid** off for a single waterfall of the first channel in **Channels**. Overlapping windows reuse spectra aligned to recording time. Frequency runs left to right (0–50 Hz, capped at Nyquist), and newer times appear at the top. Color encodes one-sided power density on a fixed −20 to +40 dB scale referenced to 1 µV²/Hz. At 1,000 Hz the analysis uses 1,024-sample, mean-subtracted Hann windows with a normal hop of 128 samples. Short windows use a smaller FFT. Toggle off to return to traces at the current position.
- **Row span** sets the full voltage range of each row. **Center traces** subtracts each channel's visible median for display. The output tensor and cursor readout always use calibrated µV. Peaks outside a row are clipped visually. Amber lines mark events at their recording times.
- To start at a particular recording from Terminal, pass its path to the launcher, for example `./"Open EEG Viewer.command" "/path/to/recording.vhdr"`.

The standalone plugin is `dist/CyberEtherEEG.cep`. For persistent registration in CyberEther 2.0.0, use **CyberEther → Settings → Registry → Plugins → Add**, select the bundle, and register it. CyberEther copies the installed bundle into its plugin storage. Then open `examples/eeg-viewer.yml` or its bundled example and choose a header in **BrainVision Source**.

## Supported data

The reader handles BrainVision recordings with text headers and markers with UTF-8 channel names, multiplexed little-endian IEEE float32 recordings, and channel resolutions in µV, mV, V or nV. Output is an F32 tensor shaped `[channel, sample]` with sample and channel axes. Tensor attributes carry sample rate, names, references, marker timing and channel scope, the current zero-based frame, and valid sample count. A partial final window is padded with NaNs and the viewer leaves the unused time blank. Playback stops advancing at the last full window. Seeking can start at any frame, including the final one.

## Rebuild on Apple Silicon

The released bundle targets the installed CyberEther 2.0.0 app. Building from source requires Xcode Command Line Tools, pkg-config, Meson 1.11 or newer, Ninja, glslang, spirv-cross, Python 3 and NumPy. Use matching tagged source to generate development headers and link the plugin to the app's own Jetstream library. Run from this project folder with a separate directory for upstream source and SDK build files.

```sh
git clone --depth 1 --branch v2.0.0 https://github.com/luigifcruz/CyberEther.git ../CyberEther-2.0.0
meson setup ../CyberEther-2.0.0-sdk ../CyberEther-2.0.0 --default-library=shared --buildtype=release -Dtests=false -Dexamples=false -Dremote=disabled -Dinference=disabled
python3 tools/build.py ../CyberEther-2.0.0 ../CyberEther-2.0.0-sdk
```

Meson downloads the upstream build dependencies during SDK configuration. The packaging script uses the official 2.0.0 bundler. Running the packaged viewer needs only the app and macOS system frameworks.
