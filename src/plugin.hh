#pragma once
#include <jetstream/block.hh>
#include <jetstream/module.hh>

namespace Jetstream {
struct RecordingControls {
    std::string filepath;
    F64 startSeconds = 0, windowSeconds = 10;
    bool playing = false;
    bool paging = false;
};
struct TraceControls {
    std::string channels;
    F64 spanUV = 200;
    bool center = true;
    bool waterfall = false;
    bool allChannels = true;
    std::string filter = "raw";
    F64 highpassHz = 0.3, lowpassHz = 35;
    std::string notch = "off";
    std::string events;
    std::string display = "traces";
    F64 maxHz = 50;
    bool bandGuides = true;
    std::string estimator = "multitaper";
    std::string scale = "absolute";
    std::string montage = "custom";
    F64 eogSpanUV = 300, emgSpanUV = 100;
    bool negativeUp = false;
    bool overview = false;
    bool hypnogram = true;
    bool spindles = false;
    bool slowWaves = false;
    std::string summaryEvents = "reviewed";
    std::string summaryStage = "n2n3";
    std::string summaryPage = "tables";
    std::string epochEvents;
    F64 epochStart = -0.2, epochEnd = 0.8, baselineStart = -0.2, baselineEnd = 0;
    F64 rejectUV = 150;
    std::string epochPage = "rows";
    F64 erspStart = -1, erspEnd = 4, erspBaselineStart = -1, erspBaselineEnd = 0;
    F64 freqMinHz = 2, freqMaxHz = 40, cyclesPerHz = 0.5;
    std::string erspScale = "db";
    std::string erspPage = "ersp";
};
namespace Blocks {
struct BrainVision : Block::Config, RecordingControls {
    JST_BLOCK_TYPE(eeg_brainvision_source);
    JST_BLOCK_DOMAIN("EEG");
    JST_BLOCK_PARAMS(filepath, startSeconds, windowSeconds, playing, paging);
    JST_BLOCK_DESCRIPTION("BrainVision Source", "Browse a BrainVision recording.",
                          "Open a .vhdr header, seek in seconds and play or pause. Output is calibrated "
                          "in µV and shaped [channel, sample].")
};
struct Traces : Block::Config, TraceControls {
    JST_BLOCK_TYPE(eeg_trace_view);
    JST_BLOCK_DOMAIN("EEG");
    JST_BLOCK_NODE_SIZE(L);
    JST_BLOCK_PARAMS(channels, spanUV, center, waterfall, allChannels, filter, highpassHz, lowpassHz,
                     notch, events, display, maxHz, bandGuides,
                     estimator, scale, montage, eogSpanUV, emgSpanUV, negativeUp, overview, hypnogram, spindles,
                     slowWaves, summaryEvents, summaryStage, summaryPage, epochEvents, epochStart, epochEnd,
                     baselineStart, baselineEnd, rejectUV, epochPage, erspStart, erspEnd, erspBaselineStart,
                     erspBaselineEnd, freqMinHz, freqMaxHz, cyclesPerHz, erspScale, erspPage);
    JST_BLOCK_DESCRIPTION("EEG Trace View", "Stacked EEG waveforms and recording events.",
                          "Select channels in display order. Expand the view and hover for calibrated "
                          "sample values. Each row spans the configured voltage range.")
};
} // namespace Blocks
namespace Modules {
struct BrainVision : Module::Config, RecordingControls {
    JST_MODULE_TYPE(eeg_brainvision_source);
    JST_MODULE_PARAMS(filepath, startSeconds, windowSeconds, playing, paging);
};
struct Traces : Module::Config, TraceControls {
    JST_MODULE_TYPE(eeg_trace_view);
    JST_MODULE_PARAMS(channels, spanUV, center, waterfall, allChannels, filter, highpassHz, lowpassHz,
                      notch, events, display, maxHz, bandGuides,
                      estimator, scale, montage, eogSpanUV, emgSpanUV, negativeUp, overview, hypnogram, spindles,
                     slowWaves, summaryEvents, summaryStage, summaryPage, epochEvents, epochStart, epochEnd,
                     baselineStart, baselineEnd, rejectUV, epochPage, erspStart, erspEnd, erspBaselineStart,
                     erspBaselineEnd, freqMinHz, freqMaxHz, cyclesPerHz, erspScale, erspPage);
};
} // namespace Modules
} // namespace Jetstream
