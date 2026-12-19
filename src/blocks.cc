#include "plugin.hh"
#include <jetstream/detail/block_impl.hh>

namespace Jetstream::Blocks {
struct BrainVisionBlock : Block::Impl, DynamicConfig<BrainVision> {
    std::shared_ptr<Modules::BrainVision> config = std::make_shared<Modules::BrainVision>();
    Result configure() override {
        static_cast<RecordingControls &>(*config) = *this;
        return Result::SUCCESS;
    }
    Result define() override {
        JST_CHECK(defineInterfaceConfig("filepath", "Recording", "Choose the BrainVision .vhdr file.",
                                        {{"type", "filepicker"}}));
        JST_CHECK(defineInterfaceConfig("startSeconds", "Seek to",
                                        "Set the left edge of the window, in seconds.",
                                        {{"type", "float"}, {"precision", 3}, {"unit", "s"}}));
        JST_CHECK(defineInterfaceConfig("windowSeconds", "Window", "Duration of each display window.",
                                        {{"type", "float"}, {"precision", 3}, {"unit", "s"}}));
        JST_CHECK(defineInterfaceConfig("playing", "Play",
                                        "Advance in recording time. Turn off to hold this position.",
                                        {{"type", "bool"}}));
        JST_CHECK(defineInterfaceConfig("paging", "Page by window",
                                        "Snap to whole windows (epochs) and play one page at a time. "
                                        "Set Window to 30 s for sleep scoring.",
                                        {{"type", "bool"}}));
        return defineInterfaceOutput("signal", "EEG", "Calibrated channel-by-sample values in µV.");
    }
    Result create() override {
        JST_CHECK(moduleCreate("reader", config, {}));
        // The trace view moves the window by posting a seek; the reader applies it here.
        JST_CHECK(moduleBindConfigEdit("reader", "startSeconds", "startSeconds"));
        return moduleExposeOutput("signal", {"reader", "signal"});
    }
};
struct TracesBlock : Block::Impl, DynamicConfig<Traces> {
    std::shared_ptr<Modules::Traces> config = std::make_shared<Modules::Traces>();
    Result configure() override {
        // Graphs saved before 0.5 used a "waterfall" toggle; it is now a Display choice.
        if (waterfall) {
            display = "waterfall";
            waterfall = false;
        }
        static_cast<TraceControls &>(*config) = *this;
        return Result::SUCCESS;
    }
    Result define() override {
        JST_CHECK(
            defineInterfaceInput("signal", "EEG", "Connect the signal output of BrainVision Source."));
        JST_CHECK(defineInterfaceConfig(
            "montage", "Montage",
            "Presets fill Channels with derivations for this recording; edit Channels to customize.",
            {{"type", "dropdown"},
             {"options", Parser::Sequence{
                             Parser::Map{{"label", "Custom"}, {"value", "custom"}},
                             Parser::Map{{"label", "AASM sleep"}, {"value", "aasm"}},
                             Parser::Map{{"label", "10-20 subset"}, {"value", "1020"}},
                             Parser::Map{{"label", "Frontal ERP (avg ref)"}, {"value", "frontal"}},
                         }}}));
        JST_CHECK(defineInterfaceConfig(
            "channels", "Channels",
            "Comma-separated rows in display order: Name, A-B (bipolar), A-avg (average reference) or "
            "A-(B+C)/2, optionally tagged :eog, :emg, :ecg or :misc. Empty selects the first eight.",
            {{"type", "text"}}));
        JST_CHECK(defineInterfaceConfig(
            "display", "Display",
            "Traces over time, a time-frequency waterfall, averaged power spectra (PSD) of the "
            "displayed rows over the window, a whole-night summary of the spindles and slow "
            "oscillations, the average of the rows around events (event-related potentials), or their "
            "time-frequency power change and phase locking around events (ERSP and ITC).",
            {{"type", "dropdown"},
             {"options", Parser::Sequence{
                             Parser::Map{{"label", "Traces"}, {"value", "traces"}},
                             Parser::Map{{"label", "Spectral waterfall"}, {"value", "waterfall"}},
                             Parser::Map{{"label", "Power spectrum (PSD)"}, {"value", "psd"}},
                             Parser::Map{{"label", "Sleep event summary"}, {"value", "summary"}},
                             Parser::Map{{"label", "Epoch average (ERP)"}, {"value", "epochs"}},
                             Parser::Map{{"label", "Time-frequency (ERSP / ITC)"}, {"value", "ersp"}},
                         }}}));
        if (candidate()->display == "traces") {
            JST_CHECK(defineInterfaceConfig(
                "overview", "Recording overview",
                "Strip above the traces: 0–25 Hz spectrogram of the whole recording (4 s multitaper "
                "windows, mean of up to six EEG rows), computed in the background. Click it to go there.",
                {{"type", "bool"}}));
            JST_CHECK(defineInterfaceConfig(
                "hypnogram", "Hypnogram",
                "Strip above the traces showing the scored sleep stages (W, R, N1, N2, N3) over the whole "
                "recording, read from stage markers such as Sleep stage N2. Click it to go there.",
                {{"type", "bool"}}));
        }
        if (candidate()->display == "traces" || candidate()->display == "summary") {
            JST_CHECK(defineInterfaceConfig(
                "spindles", "Spindle candidates",
                "Mark sleep spindle candidates on EEG rows (YASA-style detector: relative sigma power, "
                "correlation and RMS in 12–15 Hz). The whole recording is searched in the background, only "
                "N1–N3 when it has stage markers. Candidates are not expert-scored spindles.",
                {{"type", "bool"}}));
            JST_CHECK(defineInterfaceConfig(
                "slowWaves", "Slow oscillations",
                "Mark slow oscillations on EEG rows (YASA's slow-wave detector: 0.3–1.5 Hz waves of "
                "75–350 µV peak to peak). Searched with the spindle candidates, only N2–N3 when the "
                "recording has stage markers. Alt+N and Alt+P step through them.",
                {{"type", "bool"}}));
        }
        if (candidate()->display == "summary") {
            JST_CHECK(defineInterfaceConfig(
                "summaryPage", "Page",
                "Tables of counts, densities and measurements per row, or the event-locked average "
                "waveforms with the slow-wave phase at the sigma peak.",
                {{"type", "dropdown"},
                 {"options", Parser::Sequence{
                                 Parser::Map{{"label", "Tables"}, {"value", "tables"}},
                                 Parser::Map{{"label", "Waveforms"}, {"value", "waveforms"}},
                             }}}));
            JST_CHECK(defineInterfaceConfig(
                "summaryEvents", "Summarise",
                "Which events the summary counts: those not rejected in review (accepted, unreviewed and "
                "added by hand), only accepted and added ones, or every detected event.",
                {{"type", "dropdown"},
                 {"options", Parser::Sequence{
                                 Parser::Map{{"label", "Not rejected"}, {"value", "reviewed"}},
                                 Parser::Map{{"label", "Accepted only"}, {"value", "accepted"}},
                                 Parser::Map{{"label", "All detected"}, {"value", "detected"}},
                             }}}));
            JST_CHECK(defineInterfaceConfig(
                "summaryStage", "Sleep stages",
                "Stages the summary covers; densities are per minute of these stages. Ignored for "
                "recordings without stage markers.",
                {{"type", "dropdown"},
                 {"options", Parser::Sequence{
                                 Parser::Map{{"label", "N2 + N3"}, {"value", "n2n3"}},
                                 Parser::Map{{"label", "N2"}, {"value", "n2"}},
                                 Parser::Map{{"label", "N3"}, {"value", "n3"}},
                                 Parser::Map{{"label", "N1"}, {"value", "n1"}},
                                 Parser::Map{{"label", "All stages searched"}, {"value", "all"}},
                             }}}));
        }
        if (candidate()->display == "ersp") {
            JST_CHECK(defineInterfaceConfig(
                "erspPage", "Page",
                "Event-related spectral perturbation: power against the baseline; or inter-trial "
                "coherence: how consistent the phase is across epochs (0 to 1). Click a tile to expand it.",
                {{"type", "dropdown"},
                 {"options", Parser::Sequence{
                                 Parser::Map{{"label", "ERSP (power change)"}, {"value", "ersp"}},
                                 Parser::Map{{"label", "ITC (phase locking)"}, {"value", "itc"}},
                             }}}));
            if (candidate()->erspPage == "ersp") {
                JST_CHECK(defineInterfaceConfig(
                    "erspScale", "Power change",
                    "Power against its mean over the baseline: dB (10·log10 of the ratio) or percent change.",
                    {{"type", "dropdown"},
                     {"options", Parser::Sequence{
                                     Parser::Map{{"label", "dB"}, {"value", "db"}},
                                     Parser::Map{{"label", "Percent"}, {"value", "percent"}},
                                 }}}));
            }
            JST_CHECK(defineInterfaceConfig(
                "epochEvents", "Epoch events",
                "Comma-separated marker types or descriptions, e.g. S  1,S  2 or T1,T2; each label is a "
                "condition. Empty takes every marker except sleep stages and segments.",
                {{"type", "text"}}));
            JST_CHECK(defineInterfaceConfig("erspStart", "Epoch start", "Start of each epoch relative to its event.",
                                            {{"type", "float"}, {"precision", 3}, {"unit", "s"}}));
            JST_CHECK(defineInterfaceConfig("erspEnd", "Epoch end", "End of each epoch relative to its event.",
                                            {{"type", "float"}, {"precision", 3}, {"unit", "s"}}));
            JST_CHECK(defineInterfaceConfig("erspBaselineStart", "Baseline start",
                                            "Start of the interval whose mean power is the reference.",
                                            {{"type", "float"}, {"precision", 3}, {"unit", "s"}}));
            JST_CHECK(defineInterfaceConfig("erspBaselineEnd", "Baseline end",
                                            "End of the baseline interval.",
                                            {{"type", "float"}, {"precision", 3}, {"unit", "s"}}));
            JST_CHECK(defineInterfaceConfig("freqMinHz", "Lowest frequency",
                                            "Lowest wavelet frequency; frequencies step by 1 Hz.",
                                            {{"type", "float"}, {"precision", 1}, {"unit", "Hz"}}));
            JST_CHECK(defineInterfaceConfig("freqMaxHz", "Highest frequency", "Highest wavelet frequency.",
                                            {{"type", "float"}, {"precision", 1}, {"unit", "Hz"}}));
            JST_CHECK(defineInterfaceConfig(
                "cyclesPerHz", "Cycles per Hz",
                "Wavelet cycles per Hz of its frequency (0.5: n_cycles = f / 2, as in MNE's tutorials). "
                "More cycles sharpen frequency and blur time.",
                {{"type", "float"}, {"precision", 2}}));
            JST_CHECK(defineInterfaceConfig(
                "rejectUV", "Reject above",
                "Drop an epoch when any EEG row's peak-to-peak amplitude in it exceeds this, as MNE's "
                "reject. 0 keeps every epoch.",
                {{"type", "float"}, {"precision", 0}, {"unit", "µV"}}));
        }
        if (candidate()->display == "epochs") {
            JST_CHECK(defineInterfaceConfig(
                "epochPage", "Page",
                "One tile per row with the conditions overlaid (click a tile to expand it), or a "
                "butterfly plot of every row per condition with the global field power under it.",
                {{"type", "dropdown"},
                 {"options", Parser::Sequence{
                                 Parser::Map{{"label", "Rows"}, {"value", "rows"}},
                                 Parser::Map{{"label", "Butterfly + GFP"}, {"value", "butterfly"}},
                             }}}));
            JST_CHECK(defineInterfaceConfig(
                "epochEvents", "Epoch events",
                "Comma-separated marker types or descriptions to average, e.g. S  1,S  2 or T1,T2; each "
                "label is a condition. Empty takes every marker except sleep stages and segments.",
                {{"type", "text"}}));
            JST_CHECK(defineInterfaceConfig("epochStart", "Epoch start", "Start of each epoch relative to its event.",
                                            {{"type", "float"}, {"precision", 3}, {"unit", "s"}}));
            JST_CHECK(defineInterfaceConfig("epochEnd", "Epoch end", "End of each epoch relative to its event.",
                                            {{"type", "float"}, {"precision", 3}, {"unit", "s"}}));
            JST_CHECK(defineInterfaceConfig("baselineStart", "Baseline start",
                                            "Start of the interval whose mean is subtracted from each epoch.",
                                            {{"type", "float"}, {"precision", 3}, {"unit", "s"}}));
            JST_CHECK(defineInterfaceConfig("baselineEnd", "Baseline end",
                                            "End of the baseline interval; equal to its start for no baseline.",
                                            {{"type", "float"}, {"precision", 3}, {"unit", "s"}}));
            JST_CHECK(defineInterfaceConfig(
                "rejectUV", "Reject above",
                "Drop an epoch when any EEG row's peak-to-peak amplitude in it exceeds this, as MNE's "
                "reject. 0 keeps every epoch.",
                {{"type", "float"}, {"precision", 0}, {"unit", "µV"}}));
        }
        if (candidate()->display == "waterfall") {
            JST_CHECK(defineInterfaceConfig("allChannels", "All-channel grid",
                                            "Show every channel. Click a tile to expand it.",
                                            {{"type", "bool"}}));
        }
        if (candidate()->display == "waterfall") {
            JST_CHECK(defineInterfaceConfig(
                "estimator", "Spectral estimate",
                "Multitaper (3 DPSS tapers, NW 2) gives the least speckle; Welch averages three "
                "half-length Hann segments; Hann is a single periodogram.",
                {{"type", "dropdown"},
                 {"options", Parser::Sequence{
                                 Parser::Map{{"label", "Multitaper"}, {"value", "multitaper"}},
                                 Parser::Map{{"label", "Welch"}, {"value", "welch"}},
                                 Parser::Map{{"label", "Single Hann"}, {"value", "hann"}},
                             }}}));
        }
        if (candidate()->display == "waterfall" || (candidate()->display == "traces" && candidate()->overview)) {
        JST_CHECK(defineInterfaceConfig(
            "scale", "Power scale",
            "Absolute dB re 1 µV²/Hz, or dB relative to each channel's median spectrum over the "
            "window, which removes the 1/f slope.",
            {{"type", "dropdown"},
             {"options", Parser::Sequence{
                             Parser::Map{{"label", "Absolute dB"}, {"value", "absolute"}},
                             Parser::Map{{"label", "Relative to median"}, {"value", "relative"}},
                         }}}));
        }
        if (candidate()->display == "waterfall" || candidate()->display == "psd") {
            JST_CHECK(defineInterfaceConfig("maxHz", "Max frequency",
                                            "Upper frequency of spectral displays, capped at Nyquist. "
                                            "25 Hz covers most sleep activity.",
                                            {{"type", "float"}, {"precision", 1}, {"unit", "Hz"}}));
            JST_CHECK(defineInterfaceConfig("bandGuides", "Band guides",
                                            "Mark δ 0.5–4, θ 4–8, α 8–12, σ 11–16 and β 16–30 Hz.",
                                            {{"type", "bool"}}));
        }
        JST_CHECK(defineInterfaceConfig(
            "events", "Events",
            "Comma-separated marker types or descriptions to show, e.g. Stimulus,R  1 or T1,T2. Empty "
            "shows all. In the view, press N or P to jump to the next or previous shown event.",
            {{"type", "text"}}));
        JST_CHECK(defineInterfaceConfig("spanUV", "Row span",
                                        "Full vertical voltage range of each trace.",
                                        {{"type", "float"}, {"unit", "µV"}}));
        JST_CHECK(defineInterfaceConfig("eogSpanUV", "EOG row span",
                                        "Vertical range of EOG rows (LOc, ROc, E1, E2 or :eog).",
                                        {{"type", "float"}, {"unit", "µV"}}));
        JST_CHECK(defineInterfaceConfig("emgSpanUV", "EMG row span",
                                        "Vertical range of EMG rows (Chin, EMG or :emg).",
                                        {{"type", "float"}, {"unit", "µV"}}));
        JST_CHECK(defineInterfaceConfig("negativeUp", "Negative up",
                                        "Plot negative voltage upward, as in clinical EEG and many ERP figures.",
                                        {{"type", "bool"}}));
        JST_CHECK(defineInterfaceConfig("center", "Center traces",
                                        "Subtract each visible channel’s window median for display.",
                                        {{"type", "bool"}}));
        JST_CHECK(defineInterfaceConfig(
            "filter", "Display filter",
            "Zero-phase filtering of the traces, epoch averages and time-frequency displays. Sleep uses 0.3–35 Hz for EEG/EOG and 10–100 Hz "
            "for EMG; Motor imagery keeps the 8–30 Hz mu and beta rhythms. Readouts and the output "
            "tensor stay raw.",
            {{"type", "dropdown"},
             {"options", Parser::Sequence{
                             Parser::Map{{"label", "Raw"}, {"value", "raw"}},
                             Parser::Map{{"label", "Sleep (AASM)"}, {"value", "sleep"}},
                             Parser::Map{{"label", "ERP 0.1–30 Hz"}, {"value", "erp"}},
                             Parser::Map{{"label", "Motor imagery 8–30 Hz"}, {"value", "mi"}},
                             Parser::Map{{"label", "Custom"}, {"value", "custom"}},
                         }}}));
        if (candidate()->filter == "custom") {
            JST_CHECK(defineInterfaceConfig("highpassHz", "High-pass",
                                            "Custom high-pass cutoff. 0 disables it.",
                                            {{"type", "float"}, {"precision", 2}, {"unit", "Hz"}}));
            JST_CHECK(defineInterfaceConfig("lowpassHz", "Low-pass",
                                            "Custom low-pass cutoff. 0 disables it.",
                                            {{"type", "float"}, {"precision", 1}, {"unit", "Hz"}}));
        }
        return defineInterfaceConfig("notch", "Line-noise notch",
                                     "Mains notch for filtered views (Sleep, ERP, Motor imagery and Custom).",
                                     {{"type", "dropdown"},
                                      {"options", Parser::Sequence{
                                                      Parser::Map{{"label", "Off"}, {"value", "off"}},
                                                      Parser::Map{{"label", "50 Hz"}, {"value", "50"}},
                                                      Parser::Map{{"label", "60 Hz"}, {"value", "60"}},
                                                  }}});
    }
    Result create() override {
        JST_CHECK(moduleCreate("traces", config, {{"signal", inputs().at("signal")}}));
        // Montage presets write their derivations into Channels (and editing reverts to Custom).
        JST_CHECK(moduleBindConfigEdit("traces", "channels", "channels"));
        return moduleBindConfigEdit("traces", "montage", "montage");
    }
};
JST_REGISTER_BLOCK(BrainVisionBlock, {"eeg_brainvision_source"});
JST_REGISTER_BLOCK(TracesBlock, {"eeg_trace_view"});
} // namespace Jetstream::Blocks
