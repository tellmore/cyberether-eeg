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
        return defineInterfaceOutput("signal", "EEG", "Calibrated channel-by-sample values in µV.");
    }
    Result create() override {
        JST_CHECK(moduleCreate("reader", config, {}));
        return moduleExposeOutput("signal", {"reader", "signal"});
    }
};
struct TracesBlock : Block::Impl, DynamicConfig<Traces> {
    std::shared_ptr<Modules::Traces> config = std::make_shared<Modules::Traces>();
    Result configure() override {
        static_cast<TraceControls &>(*config) = *this;
        return Result::SUCCESS;
    }
    Result define() override {
        JST_CHECK(
            defineInterfaceInput("signal", "EEG", "Connect the signal output of BrainVision Source."));
        JST_CHECK(defineInterfaceConfig(
            "channels", "Channels",
            "Comma-separated labels in display order. Empty selects the first eight.",
            {{"type", "text"}}));
        JST_CHECK(defineInterfaceConfig("waterfall", "Spectral waterfall",
                                        "Show time-frequency power for the current recording window.",
                                        {{"type", "bool"}}));
        JST_CHECK(defineInterfaceConfig("allChannels", "All-channel grid",
                                        "In waterfall mode, show every channel. Click a tile to expand it.",
                                        {{"type", "bool"}}));
        JST_CHECK(defineInterfaceConfig("spanUV", "Row span",
                                        "Full vertical voltage range of each trace.",
                                        {{"type", "float"}, {"unit", "µV"}}));
        return defineInterfaceConfig("center", "Center traces",
                                     "Subtract each visible channel’s window median for display.",
                                     {{"type", "bool"}});
    }
    Result create() override {
        return moduleCreate("traces", config, {{"signal", inputs().at("signal")}});
    }
};
JST_REGISTER_BLOCK(BrainVisionBlock, {"eeg_brainvision_source"});
JST_REGISTER_BLOCK(TracesBlock, {"eeg_trace_view"});
} // namespace Jetstream::Blocks
